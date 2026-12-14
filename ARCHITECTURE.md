# GPU.Boats 系统架构设计（ARCHITECTURE.md）

**文档版本：** v1.0（基于 Phase 0 实测与 ADR 定稿）  
**制定日期：** 2026-12-13

---

## 1. 总体分层架构

```mermaid
flowchart TD
    subgraph Harness["AI Harness / 用户层"]
        H1["Antigravity / Claude Code / Codex"]
        H2["Browser (Web Console + A2UI Surface)"]
        H3["Developer Terminal (CLI)"]
    end

    subgraph Edge["TLS 1.3 + PQC 接入层"]
        Caddy["Caddy 2.10+ (TLS 1.3 / X25519MLKEM768)"]
    end

    subgraph ControlPlane["GPU.Boats Control Plane (Python 3.15.3 / Granian workers=1 / flock)"]
        API["FastAPI 0.168 REST + SSE"]
        MCP["FastMCP 4.2 (stdio / Streamable HTTP)"]
        SVC["Unified Domain Services (Job / Template / Account / Budget / Artifact)"]
        SCHED["Single-Table Async Scheduler + Lease Heartbeat + Reconciler"]
        VAULT["CredentialVault (AES-256-GCM + /dev/shm tmpfs + LogSanitizer)"]
        ADAPTER["ComputeProvider Interface -> ColabAdapter (0.8.1) / MockProvider"]
    end

    subgraph Storage["本地持久化层"]
        DB["SQLite (aiosqlite WAL / 预留 pyturso 1.0 接口)"]
        FS["Artifacts & 0700 Sanitized Logs & Per-Account HOME"]
    end

    subgraph Remote["远端算力层"]
        Colab["Google Colab Managed Runtime (CPU / T4 / L4 / A100 / H100)"]
    end

    H1 -->|MCP| MCP
    H1 -->|HTTPS| Caddy
    H2 -->|HTTPS + SSE| Caddy
    H3 -->|HTTPS REST| Caddy
    Caddy -->|127.0.0.1| API
    API --> SVC
    MCP -->|REST / In-Process| SVC
    SVC --> DB
    SVC --> SCHED
    SCHED --> ADAPTER
    ADAPTER --> VAULT
    ADAPTER -->|subprocess + OpenSSL 3.5 PQC| Colab
    ADAPTER --> FS
```

### 硬架构约束（由 `Tach` 强制执行）
1. **单向依赖规则**：`api` / `mcp` / `cli` → `services` → `scheduler` / `templates` / `providers` → `storage` / `security`。严禁 `providers` 反向 import `api`，严禁 `api` 直接绕过 `services` 调用 `ColabAdapter` 或执行子进程。
2. **单写进程模型**：生产与开发均运行 **Granian `workers=1`**，并在启动时获取数据目录 `flock` 独占锁，防止多进程并发运行多份调度器、心跳协程或 Reconciler。本地 `stdio` MCP 客户端以**独立无状态转发进程**运行，通过 REST API（`127.0.0.1:8000`）调用 Control Plane，**严禁在 stdio MCP 进程内重复启动调度器或直接打开 SQLite 写入**。

---

## 2. 单表异步调度器与状态机设计

### 2.1 核心数据模型（SQLite WAL）

| 表名 | 核心字段与约束 | 职责 |
|---|---|---|
| `accounts` | `id (PK)`, `provider`, `label`, `email`, `status`, `cu_balance`, `max_monthly_cu`, `created_at` | 授权账号与预算配额 |
| `jobs` | `id (UUIDv7 PK)`, `account_id (NOT NULL FK)`, `idempotency_key (NOT NULL)`, `payload_hash (NOT NULL)`, `template_name`, `payload_json (NOT NULL)`, `status (NOT NULL)`, `runtime_id`, `runtime_cleanup_state (NOT NULL DEFAULT 'none')`, `attempt (NOT NULL DEFAULT 0)`, `max_attempts (NOT NULL DEFAULT 2)`, `lease_owner`, `lease_epoch (NOT NULL DEFAULT 0)`, `lease_expires_at`, `timeout_seconds (NOT NULL)`, `max_cu_budget (NOT NULL)`, `estimated_cu (NOT NULL DEFAULT 0)`, `error_code`, `error_message`, `created_at/updated_at/started_at/finished_at` | 单表即任务队列与业务真相；约束 `UNIQUE(account_id, idempotency_key)`；`runtime_cleanup_state` 枚举为 `none \| active \| cleanup_pending \| released \| cleanup_unknown`；不变式 `CHECK(status != 'succeeded' OR runtime_cleanup_state = 'released')`（因 `NOT NULL` 不会产生 SQL `NULL` 绕过）；索引 `idx_jobs_status_created(status, created_at)` |
| `runtimes` | `id (UUIDv7 PK)`, `account_id (NOT NULL FK)`, `job_id`, `attempt_token (NOT NULL UNIQUE)`, `provider_runtime_id`, `lease_epoch (NOT NULL DEFAULT 0)`, `accelerator (NOT NULL)`, `state (NOT NULL)`, `created_at/last_seen_at/stopped_at` | 本地登记的远端实例，约束 `UNIQUE(account_id, provider_runtime_id)`，支持创建前 `provider_runtime_id=NULL` 的 Write-ahead 登记 |
| `job_events` | `id (PK)`, `job_id (NOT NULL)`, `event_type (NOT NULL)`, `detail_json (<=4096B)`, `created_at (NOT NULL)` | 结构化状态变更审计（日志正文写 `0700` 文件不入库） |
| `usage_snapshots` | `id (PK)`, `account_id (NOT NULL FK)`, `cu_balance (NOT NULL)`, `usage_rate_per_hr (NOT NULL)`, `active_assignments (NOT NULL)`, `sampled_at (NOT NULL)` | 周期采样 CU 余额与消耗速率，支持预算陈旧策略判断与并发预算预留 |
| `artifacts` | `id (PK)`, `job_id (NOT NULL)`, `direction (input\|output)`, `filename`, `rel_path`, `size_bytes`, `sha256`, `created_at`, `expires_at` | 输入/输出文件索引与完整性校验 |
| `api_keys` | `id (PK)`, `name`, `key_prefix`, `key_hash (Argon2id/SHA256)`, `scopes`, `revoked_at`, `created_at` | CLI / MCP / API 访问凭证（仅创建时返回明文一次） |

### 2.2 状态机与并发防脑裂协议

```mermaid
stateDiagram-v2
    [*] --> queued
    queued --> provisioning: 双守卫原子抢锁 (lease_epoch++)
    queued --> cancelled: 取消
    provisioning --> uploading: WAL 登记 + colab new 成功
    uploading --> running: 上传脚本与输入完成
    running --> downloading: 远端执行完成
    downloading --> stopping: 产物下载与校验完成
    stopping --> succeeded: colab stop 确认 (cleanup=released)

    provisioning --> cancel_requested
    uploading --> cancel_requested
    running --> cancel_requested
    downloading --> cancel_requested
    cancel_requested --> cancelled: killpg -> 对账 -> stop -> 确认释放
    cancel_requested --> interrupted: 释放未确认 (cleanup_unknown)

    provisioning --> failed
    uploading --> failed
    running --> failed
    downloading --> failed
    stopping --> failed: 释放失败 (cleanup_unknown)
    provisioning --> interrupted: SIGKILL / 租约过期
    uploading --> interrupted: SIGKILL / 租约过期
    running --> interrupted: SIGKILL / 租约过期 / 远端被回收
    downloading --> interrupted: SIGKILL / 租约过期
```

1. **幂等提交**：`INSERT INTO jobs ... ON CONFLICT(account_id, idempotency_key) DO NOTHING RETURNING id`。冲突时回查 `payload_hash`：一致则返回原 `job_id`，不一致返回 `409 Conflict`。
2. **双守卫原子抢锁**：先 `SELECT id FROM jobs WHERE status='queued' ORDER BY created_at ASC LIMIT 1`，再执行：
   ```sql
   UPDATE jobs
   SET status='provisioning', lease_owner=?, lease_epoch=lease_epoch+1,
       lease_expires_at=?, started_at=COALESCE(started_at, ?), updated_at=?
   WHERE id=? AND status='queued' AND (lease_expires_at IS NULL OR lease_expires_at < ?)
   RETURNING *;
   ```
   每次 `fetchone()` 后必须显式 `await cur.close()` 再 `commit()`（兼容未来切换 `pyturso`）。
3. **全写入围栏与心跳（10s 间隔 / 30s TTL）**：不仅心跳，**Worker 发起的每一次 `jobs` 状态推进**都必须带 `WHERE id=? AND lease_owner=? AND lease_epoch=? AND status=? RETURNING id` 守卫。若返回 0 行，Worker 立即中止本地执行，绝不覆写终态。（边界说明：数据库围栏可防止状态覆盖，但无法撤销已经发出到远端的 HTTP/CLI 副作用，因此必须配合按账号互斥与 Reconciler 止损。）
4. **重试语义**：`attempt` 仅在① 明确确认远端尚未创建实例时的自动退避重试，或② 用户显式发起人工 `POST /jobs/{id}/retry` 时递增；`SIGKILL`/断网导致远端状态未知时**绝不自动重跑 GPU**。
5. **有界可重试取消协议（规避创建竞态）**：Worker 在阶段边界及运行中每 2~3s 检查 `cancel_requested`（叠加内存 `asyncio.Event` 唤醒）；一旦触发，**严格按以下有界可重试序列执行**：
   - ① 将 `runtime_cleanup_state` 置为 `cleanup_pending`；
   - ② `os.killpg` 终止本地正在进行的 `new`/`upload`/`exec`/`download` 子进程组并等待其退出（防止 `new` 在 `stop` 之后才返回创建成功）；
   - ③ 读取 `sessions.json` 与远端 `colab sessions` 对账，获取已确认归属的 `m-s-...` Endpoint；
   - ④ 幂等调用 `colab stop --session m-s-...`（最多重试 3 次），随后再次查询 `colab sessions` 确认该实例已消失；
   - ⑤ 仅当确认实例已消失后，才写 `status='cancelled'` 与 `runtime_cleanup_state='released'`；若网络故障导致无法确认，写入 `runtime_cleanup_state='cleanup_unknown'` 并告警，**禁止提前标记 `released`**。
6. **崩溃恢复与归属判定边界（Reconciler）**：进程启动时及每 60s 巡检一次。
   - **仅自动停止能证明归属的实例**（本地 `sessions.json` 中存在 `casa-<attempt_token>` 映射，或 `runtimes.provider_runtime_id` 精确匹配）；
   - 若远端 `colab sessions` 出现无法归属的 `[?]` 实例，或某任务在 `creating` 阶段崩溃且 `provider_runtime_id` 未落库，系统**不得盲目误杀外部会话**，而是将其标为 `cleanup_unknown`、**自动冻结该账号的新 GPU 申请并发出高优先级告警**，等待人工核对处置。

---

## 3. ComputeProvider 抽象与 ColabAdapter（0.8.1 实测架构）

### 3.1 Provider 抽象与能力发现
`ComputeProvider` 协议定义：`info()`, `capabilities()`, `validate_account()`, `get_usage()`, `list_sessions()`, `create_runtime()`, `upload()`, `execute()`, `download()`, `stop_runtime()`。
通过 `ProviderCapabilities` 声明能力边界（例如 Colab 支持按 `m-s-...` 终止与余额查询，不支持永久在线公网服务）。

### 3.2 `ColabAdapter` 关键实现细节（基于 0.8.1 实测）
- **独立 `uv tool` 隔离**：`google-colab-cli==0.8.1` + `keyrings-alt==5.0.2` 安装在独立工具环境，不与控制平面 venv 混装；全部调用经 `asyncio.create_subprocess_exec`（参数列表，禁 `shell=True`，开启 `start_new_session=True`）。
- **双目录隔离模型（ADR-02）**：
  - `$HOME` = `data/state/<account_id>/home`（`0700` 持久化，供 `colab_cli/state.py` 维护 `~/.config/colab-cli/sessions.json`，零 token）；
  - `$XDG_DATA_HOME` = `/dev/shm/gpu-boats-run/<account_id>-<pid>-<rand>/data`（`0700` tmpfs，单次调用窗口解密注入 `PlaintextKeyring`，退出立即回写密文并清零删除）。
- **唯一归属命名与 Endpoint 绑定**：使用 16 位以上高熵唯一 `attempt_token` 命名（`casa-<attempt_token>`，避免短 ID 碰撞）；`colab new --session casa-<attempt_token>` 成功后，立刻在账号级互斥锁保护下解析持久化 `sessions.json`，取出真实远端 Endpoint（`m-s-...`）写入 `runtimes.provider_runtime_id`。
- **输出契约解析**：针对 `0.8.1` 的人类可读输出（`Current balance: ...`、`[name] m-s-... | Hardware: ...`）编写专用解析器，并配合 `fixtures/` Golden 回归测试。

---

## 4. 声明式模板系统架构

```text
templates/
├── gpu-smoke-test/
│   ├── template.yaml
│   └── run.py
├── embedding-batch/
│   ├── template.yaml
│   └── run.py
└── rerank-batch/
    ├── template.yaml
    └── run.py
```

- **`template.yaml` 契约**：定义 `name`、`version`、`entrypoint`、`recommended_accelerators`、`default_timeout_seconds`、`max_timeout_seconds`、`estimated_cu_per_hour`、`parameters`（标准 JSON Schema）、`inputs`、`outputs`、`ui_hints`（供前端与 A2UI 渲染）。
- **一处定义、四端复用**：同一份 `template.yaml` 同时驱动：① REST API 请求校验；② Web UI 动态表单；③ CLI 参数校验；④ FastMCP `run_template` Tool Schema。
- **执行安全**：模板脚本必须内置 `signal.alarm(GPUBOATS_TIMEOUT_SECONDS)` 远端自杀保护，与本地 watchdog 形成双端超时；远端依赖固定精确版本，禁止无锁 `pip install`。

---

## 5. 统一入口（REST / CLI / FastMCP 4）与前端 + A2UI 架构

### 5.1 REST API（`/api/v1`）与 CLI
- 核心端点：`/providers`、`/accounts`、`/templates`、`/jobs`（`POST` 立即返回 `job_id`）、`/jobs/{id}/cancel`、`/jobs/{id}/logs`（分页 + SSE 流）、`/runtimes`、`/artifacts`、`/usage`。
- 错误体统一结构：`{"error_code": "...", "message": "...", "retryable": false}`。
- CLI 通过 REST API 与 Control Plane 通信（不绕过控制面直连 Colab），支持 `--json` 与标准 Exit Code。

### 5.2 FastMCP 4 Server
- 本地优先 `stdio` 传输，远程通过带 Bearer API Key 鉴权的 Streamable HTTP 暴露。
- 工具保持**原子且非阻塞**：`submit_job` / `run_template` 立即返回 `job_id`，`get_job_logs` 强制分页与截断上限，避免撑爆模型上下文。

### 5.3 Web 控制台与 A2UI 渐进增强
- **主控制台（Phase 3）**：React 19.3 + TypeScript + Vite 8 + Tailwind CSS v4（`@tailwindcss/vite`）+ shadcn/ui + TanStack Router/Query，覆盖所有确定性运维视图（Overview / Jobs / Templates / Runtimes / Accounts / Usage / Artifacts / Settings）。
- **A2UI 增强层（Phase 3.5 / 4）**：采用 `@a2ui/react`（具体组件与函数 API 符号以 Phase 3.5 实施时官方稳定文档核对为准）挂载声明式渲染区，将受信任的 shadcn/ui 组件注册为 **Trusted Catalog**，仅用于：
  1. 模板计算结果的结构化预览（如 Embedding 维度统计、Rerank Top-K 对比表、产物下载卡）；
  2. 任务失败时的 Agent 诊断与参数调整建议卡片；**所有触发计算/重试等有副作用的动作必须走服务端鉴权、预算校验、防重放与人类显式确认**，绝不执行 LLM 生成的任意 HTML/JS。

---

## 6. 传输安全与 TLS 1.3 PQC 分段架构

TLS 1.3 与 PQC 混合密钥交换（`X25519MLKEM768`）按独立连接段分别管理，默认采用 **PQC 优先兼容模式**（优先协商 `X25519MLKEM768`，对方不支持时允许回退 `X25519`/`secp256r1`；同时提供可选“严格模式”配置）：

| 连接段 | 终止点 / TLS 栈 | 最低 TLS 版本与策略 | PQC 状态 |
|---|---|---|---|
| **Client ↔ 源站反代（直连）** | Caddy 2.10+（Go 1.24+ `crypto/tls`） | 强制 TLS 1.3；`curves x25519mlkem768 x25519 secp256r1` | 默认优先 `X25519MLKEM768` |
| **Client ↔ Cloudflare Edge** | Cloudflare Edge | TLS 1.3 优先 | 由 Cloudflare 边缘策略决定（发布时实测验证） |
| **Cloudflare Edge ↔ 源站 Caddy** | Cloudflare 回源 ↔ Caddy 2.10+ | Full (Strict) TLS 1.3 | **待实测验证**（不可因源站支持即假定回源已协商 PQC） |
| **Control Plane / CLI ↔ Google & HF** | Python 3.15.3 + OpenSSL 3.5 LTS（`3.5.10`） | 默认 TLS 1.3 优先，严禁 `verify=False` 或降级至 `< TLS 1.2` | 由 OpenSSL 3.5 与远端服务器共同协商，Phase 1/3 记录实测结果 |

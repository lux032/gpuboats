# Colab.casa Phase 0 POC 实施方案（Python 3.15 + 纯自建）

**文档版本：** v0.2（已基于 Pi / DeepSeek V4.1 Flash 独立评审修正）  
**制定日期：** 2026-12-13  
**项目名称：** Colab.casa（`colab.casa`）  
**技术路线：** Python 3.15.3（标准构建）+ FastAPI + Granian（`>=2.8.0`）+ 纯自建单表异步调度 + 本地嵌入式 Turso (`pyturso`) 优先（`aiosqlite` 对照）+ `google-colab-cli` (Managed Runtime + headless `oauth2`) + 声明式模板系统

---

## 1. Phase 0 目标与二值硬门禁（Go / No-Go）

Phase 0 仅验证决定后续架构成败的 4 个核心假设，不开发完整 Web UI。每项假设均设**二值判据**，未全部 PASS 前不得进入 Phase 1（任何核心组件被迫降级均须记录 ADR 并重新评估后再放行）：

| 门禁 | 验证目标 | PASS 判据 | FAIL / 降级触发 |
|---|---|---|---|
| **Gate 1** | Python 3.15.3 标准构建生态可用性 | `fastapi`、`pydantic`、`granian>=2.8.0`、`fastmcp`、`ruff`、`ty`、`pytest` 在 Python 3.15.3 下全部可安装导入并通过单元测试；`google-colab-cli` 在独立 `uv tool` 环境下运行正常 | 若控制平面核心依赖无可用 wheel 且无法构建，记录精确阻断点并转 Phase 0.5 评估版本 |
| **Gate 2** | 本地嵌入式存储 + 单表异步调度可靠性 | `pyturso`（本地文件库）或对照 `aiosqlite`（WAL）通过原子抢锁（带 `lease_epoch` 围栏）、幂等冲突、20 并发读写、取消传播与 `SIGKILL` 崩溃恢复全套测试，无双跑、无死锁 | `pyturso` 若在 SQL/锁/稳定性不达标，按同套压测数据正式拍板切 `aiosqlite`（WAL + 单写锁） |
| **Gate 3** | 无头 `oauth2` 凭证安全 + Managed Runtime 全链路 | 真实 `colab --auth oauth2` 跑通；`kill -9` 后重启自动清扫临时凭证目录且全量扫描无明文残留；CPU 全生命周期 + 取消 + `SIGKILL` 孤儿回收实测通过；1 次受控 GPU 烟测通过并确认释放 | 若 CLI 不支持远端命名/标记，明确采用“单账号独占接管”或人工确认策略并写入 ADR |
| **Gate 4** | 声明式模板系统端到端闭环 | `gpu-smoke-test` 与 `embedding-batch`（小样本）通过 `template.yaml` 参数校验、依赖锁定、双端超时、预算护栏、远端执行与产物完整性校验 | 修正模板规范直至端到端通过 |

---

## 2. OVH PVE 开发 VM 规划（`VM 290: colab-casa-dev`）

所有 Phase 0 开发与验证均在独立隔离的 Debian 13 开发 VM 中执行，确保本地宿主机零污染。

| 参数 | 配置 | 安全与隔离约束 |
|---|---|---|
| **VMID / Name** | `colab-casa-dev` | 独立隔离开发机，确认无 IP 与端口冲突 |
| **系统镜像** | 官方 Debian 13 genericcloud（核对 SHA512 校验和） | 不复用未知状态的旧镜像；Cloud-Init 仅注入 SSH 公钥，禁用密码登录与 root SSH |
| **CPU / 内存 / 磁盘** | 4 vCPU (`host`) / 4096 MiB RAM / 32 GiB (sparse) | 确认 `/dev/shm` 容量 |
| **网络** | 私有 NAT 内网（如 `10.20.0.x/24`） | 仅 NAT 内网，不暴露公网端口，**严禁修改宿主机防火墙与网络配置** |
| **运行时隔离** | 非 root 用户 `dev`，SSH 密钥登录；**Phase 0 不在 VM 内安装 Docker、不给 `dev` 赋 `docker` 组权限** | 裸机 `uv` 隔离最轻省内存，避免 `docker` 组等价 root 风险；VM 内严禁存放任何宿主机凭证 |
| **ZFS 基线快照** | 装完 `uv`、`git`、`python 3.15.3` 后、**生成任何主密钥或 Google OAuth 授权之前**打快照 `clean-base` | 确保快照 100% 不含任何 secret |

---

## 3. 实验 1：Python 3.15.3 工具链与依赖兼容矩阵

1. 在 `VM 290` 安装 `uv`，拉取 **Python 3.15.3 标准构建（非 free-threaded）**：`uv python install 3.15.3`。
2. 初始化 `poc/`（`requires-python = ">=3.15.3,<3.16"`），安装并记录每个核心依赖的**精确版本与 wheel tag**（`cp315` / `abi3` / `sdist`）：
   - 运行依赖：`fastapi`、`pydantic`、`granian>=2.8.0`、`pyturso`、`aiosqlite`、`fastmcp`、`cryptography`、`pyyaml`、`httpx`。
   - 护栏依赖：`ruff`、`ty`、`pytest`、`pytest-asyncio`。
3. **`google-colab-cli` 环境彻底解耦**：
   - 使用固定版本安装至独立 `uv tool` 环境：`uv tool install --with keyrings.alt google-colab-cli==<实测锁定的最新 0.8.x 版本>`。
   - 若上游 `google-colab-cli` 在 3.15 下存在依赖冲突，则主控平面保持 Python 3.15.3，`colab` tool 独立锁定兼容 Python 版本（如 `--python 3.13`），通过子进程边界隔离。
   - 在 `POC_REPORT.md` 记录当前 `google-colab-cli` 版本及关键行为（OS keyring 迁移、`_check_linux_keyring_locked`、`colab logout`、`--json` 与命名/标签支持情况）。

---

## 4. 实验 2：单进程单写异步调度器 + 本地嵌入式 `pyturso` 对照验证

### 4.1 明确进程与存储口径
- **存储形态**：Phase 0 与 Phase 1 均明确使用**本地嵌入式文件库**（不混用远端 `turso.sync`）。
- **单写进程架构**：明确采用 **Granian `workers=1`**（或独立 Scheduler 进程）+ 文件级 **`flock` 单实例互斥锁**，杜绝多进程并发跑多份 Reconciler/心跳。
- **客观压测口径**：已知 `pyturso` 仍为 BETA 且 `turso.aio` 底层为“阻塞连接 + 工作线程”包装，压测将如实记录 `pyturso`（本地嵌入式）与 `aiosqlite`（WAL + `busy_timeout=5000` + `asyncio.Lock`）在相同负载下的锁错误、吞吐与 P99 延迟。

### 4.2 最小数据模型（4 张表，含账号维度与防脑裂围栏）

- **`accounts`**：`id` (TEXT PK), `provider` (TEXT), `label` (TEXT), `created_at` (INTEGER)
- **`jobs`**（单表即队列与业务真相）：
  - `id` (TEXT PK, UUIDv7)
  - `account_id` (TEXT NOT NULL REFERENCES accounts(id))
  - `idempotency_key` (TEXT NOT NULL) — 约束 `UNIQUE(account_id, idempotency_key)`
  - `payload_hash` (TEXT NOT NULL) — 同 `idempotency_key` 不同 `payload_hash` 返回 `409 Conflict`，相同则返回原 Job
  - `template_name` (TEXT), `payload_json` (TEXT NOT NULL)
  - `status` (TEXT NOT NULL, `CHECK(status IN ('queued','provisioning','uploading','running','downloading','stopping','succeeded','failed','cancel_requested','cancelled','interrupted','unknown'))`)
  - `runtime_id` (TEXT, nullable)
  - `runtime_cleanup_state` (TEXT NOT NULL DEFAULT 'none', `CHECK(runtime_cleanup_state IN ('none','active','released','orphan_suspected'))`)
  - 不变式约束：`CHECK(status != 'succeeded' OR runtime_cleanup_state = 'released')`
  - `attempt` (INTEGER NOT NULL DEFAULT 0), `max_attempts` (INTEGER NOT NULL DEFAULT 2)
  - `lease_owner` (TEXT), `lease_epoch` (INTEGER NOT NULL DEFAULT 0), `lease_expires_at` (INTEGER)
  - `timeout_seconds` (INTEGER NOT NULL), `max_cu_budget` (REAL NOT NULL), `estimated_cu` (REAL NOT NULL DEFAULT 0)
  - `error_code` (TEXT), `error_message` (TEXT)
  - `created_at`, `updated_at`, `started_at`, `finished_at` (INTEGER)
  - 索引：`CREATE INDEX idx_jobs_status_created ON jobs(status, created_at)`
- **`runtimes`**（支持 Write-ahead 登记）：
  - `id` (TEXT PK, UUIDv7)
  - `account_id` (TEXT NOT NULL REFERENCES accounts(id))
  - `job_id` (TEXT)
  - `attempt_token` (TEXT NOT NULL UNIQUE) — 创建前生成的本地归属追踪标记
  - `provider_runtime_id` (TEXT, nullable) — 约束 `UNIQUE(account_id, provider_runtime_id)`（支持创建前为 NULL 的 WAL 登记）
  - `lease_epoch` (INTEGER NOT NULL DEFAULT 0)
  - `accelerator` (TEXT NOT NULL)
  - `state` (TEXT NOT NULL, `CHECK(state IN ('creating','active','stopping','stopped','orphan','unknown'))`)
  - `created_at`, `last_seen_at`, `stopped_at` (INTEGER)
- **`job_events`**：`id` (INTEGER PK AUTOINCREMENT), `job_id` (TEXT NOT NULL), `event_type` (TEXT NOT NULL), `detail_json` (TEXT, 限制 `<= 4 KiB`), `created_at` (INTEGER)

### 4.3 调度核心机制（含围栏、取消与崩溃判定）
1. **幂等提交**：验证 `INSERT INTO jobs ... ON CONFLICT(account_id, idempotency_key) DO NOTHING RETURNING id`；若未插入则回查现有记录，比对 `payload_hash`，一致返回旧 Job，不一致返回 `409 Conflict`。
2. **双守卫原子抢锁 + Fencing Token（`lease_epoch`）**：
   - 先查询候选 `id`（`WHERE status='queued' ORDER BY created_at ASC LIMIT 1`），再执行带完整守卫的条件更新：
     ```sql
     UPDATE jobs
     SET status = 'provisioning',
         lease_owner = :worker,
         lease_epoch = lease_epoch + 1,
         lease_expires_at = :exp,
         updated_at = :now
     WHERE id = :picked
       AND status = 'queued'
       AND (lease_expires_at IS NULL OR lease_expires_at < :now)
     RETURNING *;
     ```
   - 校验返回行数；0 行表示抢锁失败（含被取消或被他者领取），直接跳过。`attempt` 仅在确认未起算且真正触发重试时递增，不因进程崩溃盲目消耗额度。
3. **带围栏的心跳续租**：
   - 每 10s 执行 `UPDATE jobs SET lease_expires_at = :exp, updated_at = :now WHERE id = :id AND lease_owner = :worker AND lease_epoch = :epoch AND status NOT IN ('succeeded','failed','cancelled','interrupted','unknown')`。
   - 若 `affected_rows == 0`：立即中止本地执行，不覆盖终态，转入核对流程。
4. **取消传播与顺序协议**：
   - 取消接口执行 `UPDATE jobs SET status = 'cancel_requested', updated_at = :now WHERE id = :id AND status IN ('queued','provisioning','uploading','running','downloading')`。
   - Worker 在每个阶段边界及执行期间每 2~3s 轮询本行状态（辅以内存 `asyncio.Event` 即时唤醒）。
   - 取消执行顺序严格固定为：**先幂等调用 `colab stop`（带重试确认释放）→ 再 `os.killpg` 终止本地子进程组 → 再写 `cancelled` 与 `runtime_cleanup_state = 'released'`**。
5. **崩溃恢复判定表（`SIGKILL` 重启后由单实例 Reconciler 执行）**：
   - `creating` / `provisioning`（已 WAL 登记但未回填 `provider_runtime_id`）：查远端 `colab sessions`，按平台标记/时间窗核对并清理，任务置为 `interrupted`（不自动盲目重跑 GPU）。
   - `running` / `uploading` / `downloading` 且租约过期：先查远端 `colab sessions`；若实例已消失，标 `interrupted` + `runtime_cleanup_state='released'`；若实例仍存活，记录事件并执行安全停止（POC 阶段先止损释放并标 `interrupted`，不盲目重跑）。

---

## 5. 实验 3：`google-colab-cli` 无头 `oauth2` 安全托管与 Managed Runtime

### 5.1 威胁模型与凭证加密托管（Fail-Closed）
- **威胁模型声明**：单机 `0600` 主密钥 + `AES-256-GCM` 密文用于防范**误提交 Git、备份外泄、非授权用户读取与日志泄露**；无法防范同宿主机 root 接管（后续生产若需更高隔离再接入 `systemd-creds` / KMS）。
- **控制平面单一真源托管**：
  1. 代码内强制写死 `PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring`，并按 `account_id` 隔离创建临时 `0700` 运行目录（位于专用目录 `/dev/shm/colab-casa-run/<account_id>-<pid>-<rand>`）。
  2. 显式隔离 `HOME`、`XDG_CONFIG_HOME`、`XDG_DATA_HOME`，并**显式传参 `-c <临时目录>/oauth_config.json`**（同时清理临时 HOME 内可能存在的 legacy `token.json`），避免 `HOME` 切换引发隐式认证语义漂移。
  3. **Fail-Closed 探针**：首次执行前验证 keyring 后端实际生效（读写探针），失败直接中止，绝不降级到真实用户 HOME。
  4. **最小化明文窗口 + SIGKILL 残留清扫**：
     - 每次 CLI 调用前解密密文到临时目录；退出后立即回读（若 token 刷新则重新 `AES-256-GCM` 原子覆盖密文）并 `shred`/unlink 临时目录。
     - **启动清扫**：主进程启动时第一时间扫描并彻底删除 `/dev/shm/colab-casa-run/` 下所有历史残留目录（防 `kill -9` 跳过 `finally` 导致明文常驻 tmpfs）。
  5. **管道层流式日志脱敏（先过滤再落盘）**：`stdout`/`stderr` 在内存中逐行过脱敏过滤器（屏蔽 `Bearer`、`ya29.`、`1//` refresh token、Cookie 等模式及已知 token 指纹）后，才写入 `0700` 权限的 `data/logs/{job_id}.log`，绝不先落明文再清洗。

### 5.2 Managed Runtime 全链路与孤儿回收
1. **输出契约采样**：捕获并保存 `colab version`、`whoami`、`usage`、`sessions`、`new`、`upload`、`exec`、`download`、`stop` 的真实输出至 `poc/fixtures/`，实测是否支持 `--json` 与 Runtime 自定义名称/标签。
2. **Write-ahead 登记**：调用 `colab new` 前先在 `runtimes` 表写入 `state='creating'` + `attempt_token` 并 commit；创建成功后回填 `provider_runtime_id` 与 `state='active'`。
3. **归属判定策略**：
   - 若实测 CLI 支持自定义名称/标签：统一使用 `casa-<job_short_id>` 前缀，实现精准归属识别与自动回收。
   - 若实测 CLI 不支持命名：POC 明确采用“测试账号独占托管 + 创建时间窗核对”，并在 `POC_REPORT.md` 如实记录限制，不空口声称多用途共享账号下“绝不误杀”。
4. **故障与成本护栏测试**：
   - CPU Runtime 跑通完整闭环 + 取消测试 + `kill -9` 孤儿回收测试（并断言 `/dev/shm/colab-casa-run/` 与 `data/logs/` 无明文 token 残留）。
   - **GPU 烟测硬熔断**：代码层内置 POC 计数器，默认仅允许启动 **1 次 T4/L4**（超过需显式环境变量解锁），且强制双端超时（本地 10 分钟 watchdog + 远端脚本 `signal.alarm`）。

---

## 6. 实验 4：声明式模板系统最小原型

```text
poc/templates/
├── gpu-smoke-test/
│   ├── template.yaml
│   └── run.py
└── embedding-batch/
    ├── template.yaml
    └── run.py
```

- **`template.yaml` 规范**：声明 `name`、`version`、`recommended_accelerators`、`default_timeout_seconds`、`max_timeout_seconds`、`estimated_cu_per_hour`、`parameters`（JSON Schema）、`inputs`、`outputs`。
- **供应链与预算护栏**：
  - 模板脚本依赖必须锁定精确版本（`# /// script` + 固定版本/锁文件），禁止远端无锁 `pip install`。
  - 启动前根据 `max_cu_budget` 与 `estimated_cu_per_hour × timeout_seconds` 做预算预检；超限时拒绝启动或运行中触发取消。
  - 远端脚本内置 `signal.alarm(timeout_seconds)` 自杀保护，与本地 watchdog 形成双端超时。
- **端到端验证**：提交 `embedding-batch`（10 条中英文样本 + 轻量开源模型），验证参数校验、产物（向量文件 + `manifest.json`）下载与行数/维度校验、以及 GPU 确认释放。

---

## 7. Phase 0 交付物与退出检查清单

### 交付物
- `poc/` 最小可运行代码 + `pytest` 自动化测试套件
- `poc/fixtures/` 真实 `google-colab-cli` 输出契约样本
- `docs/POC_REPORT.md`（Python 3.15 兼容矩阵、数据库压测与 ADR、无头 OAuth2 与安全验证报告、孤儿回收日志、模板原型实测结果）

### 退出标准
- [ ] `VM 290`（`colab-casa-dev`）独立运行，`clean-base` 快照零 secret，本地 Debian 零污染。
- [ ] `ruff check`、`ty check`、`pytest` 全通过，所有依赖版本与 wheel tag 已记录锁定。
- [ ] Gate 2 通过：单进程单写 + `lease_epoch` 围栏 + 20 并发读写 + 取消 + `SIGKILL` 崩溃恢复全通过，数据库最终选型拍板。
- [ ] Gate 3 通过：真实 `colab --auth oauth2` 跑通，`kill -9` 后重启验证 `/dev/shm` 与日志目录零明文 token 残留，CPU 闭环 + 孤儿回收 + 1 次受控 GPU 烟测通过。
- [ ] Gate 4 通过：`embedding-batch` 模板端到端跑通并确认 GPU 释放。

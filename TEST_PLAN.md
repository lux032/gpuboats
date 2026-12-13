# Colab.casa 测试与验收体系（TEST_PLAN.md）

**文档版本：** v1.0  
**制定日期：** 2026-12-13

---

## 1. 测试金字塔与确定性质量门禁

Colab.casa 采用“**`VM 290` 确定性 CLI 门禁 → 第二模型独立 Review → OVH PVE `VM 290` 真实环境验收**”的三层防线，所有门禁命令均在 `VM 290` 内执行（不污染本地宿主机）。

### 1.1 确定性门禁（每次 PR / 提交必过）
| 门禁层 | 工具 | 目标与阈值 |
|---|---|---|
| **代码规范与安全静态检查** | `ruff check` + `ruff format --check` | 0 错误（启用 `E/F/I/UP/B/SIM/S/ASYNC/RUF`） |
| **静态类型检查** | `ty check` | 0 错误、0 弃用警告 |
| **模块架构边界** | `tach check`（Phase 1 引入） | 0 跨层违规 import |
| **依赖健康** | `deptry`（Phase 1 引入） | 0 未声明/未使用的生产依赖 |
| **单元与并发集成测试** | `pytest` + `pytest-asyncio` + `pytest-xdist` | 全量通过，核心调度与安全模块分支覆盖率 `>= 85%` |
| **属性测试** | `Hypothesis`（Phase 2 引入） | 针对预算估算、路径校验、日志脱敏、状态机转换生成边界用例 |
| **API 契约 Fuzz** | `Schemathesis`（Phase 2/3 VM 验收） | 基于 FastAPI `/openapi.json` 自动模糊测试，0 个 500 内部错误 |
| **前端与端到端** | `Playwright`（Phase 3 引入） | 覆盖登录、提交模板任务、SSE 日志流、取消、下载产物 |

---

## 2. CLI 输出契约与 Mock 测试

- **Golden Fixtures 回归测试**：针对锁定版本 `google-colab-cli==0.8.1`，Phase 1 启动时将 Phase 0 采集的 `poc/fixtures/` 迁移至 `tests/fixtures/colab_0_8_1/`（涵盖 `whoami`、`usage`、`sessions`、`sessions_active`、`new`、`stop` 及错误样本），所有解析器单测必须覆盖正常与异常格式。
- **升级门禁**：任何升级 `google-colab-cli` 版本的操作，必须先在 `VM 290` 重新采集真实输出并全量跑通契约测试。
- **MockProvider**：日常 CI 与高频回归默认使用 `MockProvider`（零 CU 消耗），支持注入延迟、配额不足、网络断开、远端回收等故障。

---

## 3. 必须通过的 18 项异常与安全场景矩阵

| # | 测试场景 | 预期结果 | 测试层级 |
|---|---|---|---|
| 1 | 同一 `idempotency_key` 并发提交 5 次（同 payload） | 仅创建 1 条 Job，全部返回同一 `job_id` | 集成测试 |
| 2 | 同一 `idempotency_key` 提交不同 payload | 返回 `409 Conflict`，不覆盖原任务 | 集成测试 |
| 3 | 10 个并发协程同时抢锁 1 条 `queued` 任务 | 仅 1 个胜出，`lease_epoch=1`，0 双跑 | 集成测试 |
| 4 | 租约过期被接管后，旧 Worker 发送心跳或更新状态 | 心跳返回 `False`，旧 Worker 立即中止，不覆写新态 | 集成测试 |
| 5 | `status='succeeded'` 但 `runtime_cleanup_state!='released'` | 数据库 CHECK 约束直接拒绝写入 | 集成测试 |
| 6 | 任务执行中（含 `new` 创建中）用户发起取消 | 按序执行 `killpg` + 等待退出 → 对账远端 → 幂等 `colab stop` → 二次确认消失后才写 `cancelled` + `released`；确认失败进入 `cleanup_unknown` | 集成 + VM |
| 7 | 任务排队期间被取消 | 抢锁 SQL 跳过该行，绝不申请 GPU | 集成测试 |
| 8 | 控制平面在 `colab exec` 期间被 `kill -9` | 重启后校验 PID 退出再清扫 `/dev/shm`；Reconciler 识别并停止已确认归属的 `m-s-...` 实例，任务标 `interrupted` | VM 故障注入 |
| 9 | `colab new` 成功但本地映射丢失 / 账号存在外部 `[?]` 会话 | 无法证明归属的实例进入 `cleanup_unknown` 并冻结同账号新 GPU + 告警人工核对，**绝不误杀外部会话** | VM 故障注入 |
| 10 | 任务超时（本地 watchdog / 远端 `signal.alarm`） | 触发双端超时保护，释放 GPU 并记录超时错误码 | 集成 + VM |
| 11 | 任务预估 CU 超出 `max_cu_budget` | 启动前直接拦截拒绝，不申请 Runtime | 单元测试 |
| 12 | Google OAuth2 Token 过期或失效 | 返回明确 `AUTH_EXPIRED` 错误码，引导重新授权 | 集成测试 |
| 13 | 20 并发读 + 2 并发写压测（SQLite WAL） | 0 `SQLITE_BUSY` 失败，延迟稳定 | 压测 |
| 14 | 恶意 Artifact 路径（`../../etc/passwd` / 符号链接） | 拒绝访问返回 `400/403` | 安全测试 |
| 15 | 子进程 stderr 输出含 `Bearer` / `ya29.` / `1//` 令牌 | 管道层实时脱敏为 `[REDACTED]`，磁盘日志零明文 | 安全测试 |
| 16 | `kill -9` 重启后检查 `/dev/shm` 与持久化 `HOME` | 零明文 token 残留 | 安全 + VM |
| 17 | 模板参数缺失必填项或含未知字段 | JSON Schema 校验拦截返回 `422` | 单元测试 |
| 18 | 入站与出站 TLS 1.3 PQC 分段握手验证 | 直连源站与公网边缘均验证证书链+主机名+默认客户端协商结果；验证经典回退及失败用例；Cloudflare 回源段单独观测或标明未验证 | VM 部署验收 |

---

## 4. 受控真实 GPU 验收策略（预算硬上限）

- **严禁在自动 CI 中调用真实 Colab GPU**。
- 仅在每个 Phase 里程碑验收时，在隔离开发机上人工触发受控真实测试：
  - 日常验证优先使用 **CPU Runtime**；
  - GPU 验收受代码级硬熔断保护（默认单次运行最多 1 次 T4/L4、硬超时 10 分钟、单次预算上限 `<= 2.0 CU`）；
  - 每次真实 GPU 测试结束后，必须自动断言 `colab sessions` 返回无活跃实例且 `Usage rate: 0.00/hr`。

---

## 5. 各阶段验收流程

1. 主力 Agent 完成代码并在 `VM 290` 通过全部确定性门禁（`ruff` + `ty` + `tach` + `pytest`）。
2. 调用独立第二模型（`pi-review` / `codex` / `zcode-review`）对 Git Diff 执行只读审查并核实修复 P0/P1 问题。
3. 在 `VM 290` 上执行集成/部署验收（Phase 2+ 加跑 `Schemathesis`，Phase 3+ 加跑 `Playwright`）。
4. 形成阶段验收摘要，确认无资源泄漏与安全回归后合并。

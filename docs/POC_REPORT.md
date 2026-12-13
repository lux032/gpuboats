# Colab.casa Phase 0 POC 实测报告

**报告日期：** 2026-12-13  
**执行环境：** 独立隔离开发虚拟机 `colab-casa-dev`（Debian 13 Trixie，4 vCPU / 4 GiB RAM / 32 GiB 磁盘，私有 NAT 内网，零凭证基线快照 `clean-base`）  
**总体结论：** **全部 4 项硬门禁（Gate 1 ~ Gate 4）实测通过（GO）**，具备进入 Phase 1 正式开发的全部技术与实测前提。

---

## 1. 硬门禁验收汇总

| 门禁 | 验证内容 | 状态 | 关键实测证据 |
|---|---|---|---|
| **Gate 1** | Python 3.15.3 生态与工具链 | **PASS** | 74 个主控依赖 + 71 个 `google-colab-cli` 独立工具依赖全部预编译 wheel 零编译安装；`ruff check` 0 错误、`ty check` 0 错误 |
| **Gate 2** | 单表异步调度 + 存储对照 | **PASS** | `pytest` 13/13 全通过（0.36s）；`aiosqlite 0.22.1`（0.076s）与 `pyturso 0.8.4`（0.104s）均通过幂等冲突、双守卫抢锁、`lease_epoch` 围栏、CHECK 不变式、取消传播、崩溃恢复与 20 并发读+2 写压测 |
| **Gate 3** | 无头 `oauth2` + Managed Runtime + 孤儿回收 | **PASS** | 真实无头 OAuth2 跑通并加密落盘（1377B AES-256-GCM）；CPU 全生命周期（2.95s）通过；孤儿远端 Endpoint（`m-s-...`）精准识别并终止；`/dev/shm`、持久化 `HOME`、日志目录均实现零明文 token 残留 |
| **Gate 4** | 声明式模板系统 + 1 次受控 T4 GPU | **PASS** | `embedding-batch` 模板通过 JSON Schema 校验、CU 预算预检（`0.3267 <= 2.0 CU`）、上传 10 条样本、T4 CUDA 推理 `BAAI/bge-small-zh-v1.5`（512 维归一化，44.75s）、下载 `manifest.json` + `embeddings.jsonl` 校验并释放 GPU（最终 `Active assignments: 0`） |

---

## 2. 实测锁定版本清单（Python 3.15.3）

| 类别 | 组件 | 实测锁定版本 | 3.15.3 兼容性结论 |
|---|---|---|---|
| **运行时** | CPython | `3.15.3`（标准构建，非 free-threaded） | 通过 `uv python install 3.15.3` 739ms 安装 |
| **包管理** | `uv` | `0.13.15` | 正常 |
| **Web / ASGI** | `fastapi` / `pydantic` / `granian` | `0.168.0` / `2.14.4` / `2.8.10` | 全预编译 wheel，零告警 |
| **MCP** | `fastmcp` / `mcp` | `4.2.9` / `2.3.0` | 全预编译 wheel |
| **本地数据库** | `aiosqlite` / `pyturso` | `0.22.1` / `0.8.4` | 均可运行，见第 3 节 ADR |
| **安全与配置** | `cryptography` / `pyyaml` / `httpx` | `51.0.1` / `6.0.4` / `0.29.0` | 全预编译 wheel |
| **质量护栏** | `ruff` / `ty` / `pytest` / `pytest-asyncio` | `0.17.7` / `1.4.0` / `9.2.0` / `1.5.0` | 全通过，`ty` 正常捕获 3.15 类型弃用 |
| **Colab CLI** | `google-colab-cli` + `keyrings-alt` | `0.8.1` + `5.0.2`（独立 `uv tool`） | 3.15.3 独立工具环境直接安装运行，零冲突 |

---

## 3. 核心实测发现与技术决策记录（ADR）

### ADR-01：数据库最终选型 —— 首期默认 `aiosqlite`（WAL + 单写锁），保留 `pyturso` 抽象接口
- **实测数据（20 并发读 + 2 写，50 jobs + 50 events）**：
  - `aiosqlite 0.22.1`：**0.076s**，零告警，标准 SQLite 语义完全成熟。
  - `pyturso 0.8.4`：**0.104s**，且暴露两个真实边界：
    1. `fetchone()` 后必须显式 `await cur.close()` 才能 `commit()`，否则触发 `turso.lib.OperationalError: cannot commit transaction - SQL statements in progress`；
    2. 在 Python 3.15.3 下 `pyturso/lib.py:770` 触发 `SyntaxWarning: 'return' in a 'finally' block`，且引擎仍处 pre-1.0 阶段。
- **决策**：Phase 1-2 生产默认采用 **`aiosqlite`（WAL + `busy_timeout=5000` + 单写进程 `Granian workers=1` + `flock`）**；保留 `JobStore` 的统一接口与显式 `cur.close()` 习惯，待 `pyturso` 达到 1.0 稳定版后可无缝切换。

### ADR-02：`google-colab-cli 0.8.1` 凭证与 Session 隔离模型（重大实测发现）
- **实测发现**：
  - `google-colab-cli 0.8.1` 的 `colab_cli/state.py:147` 硬编码使用 `os.path.expanduser("~/.config/colab-cli/sessions.json")`（读取 `$HOME`，忽略 `$XDG_CONFIG_HOME`）；
  - `keyrings.alt`（`PlaintextKeyring`）读取 `$XDG_DATA_HOME/python_keyring/keyring_pass.cfg`。
- **决策**：采用 **双目录分离隔离模型**：
  1. **`$HOME`** 指向按账号持久化的 `0700` 目录（`data/state/<account_id>/home`），仅保存 `sessions.json` 与 CLI 历史，启动前强制清理 legacy `token.json`，**实测确认不含任何 OAuth Token**；
  2. **`$XDG_DATA_HOME`** 指向 `/dev/shm/colab-casa-run/<run_dir>/data`（`0700` tmpfs），仅在单次 CLI 调用窗口内从 AES-256-GCM 密文解密，退出后立即加密回写并覆写删除，主进程启动时自动清扫残留目录。

### ADR-03：孤儿 Runtime 识别与回收机制
- **实测发现**：
  - `colab new --session casa-<id>` 会创建远端实例并在本地 `sessions.json` 中记录 `casa-<id> -> m-s-...`（Endpoint ID）映射；
  - 若本地 `sessions.json` 丢失，`colab sessions` 仍会列出远端实例：`[?] m-s-<endpoint_id> | Hardware: CPU | Shape: Standard | Variant: DEFAULT`；
  - `colab stop --all` 仅停止本地已跟踪会话，而 **`colab stop --session m-s-<endpoint_id>` 可直接终止任意远端孤儿实例**（本次已实测成功终止 2 个孤儿 CPU 实例）。
- **决策**：创建前先 Write-ahead 登记，创建后立即从 `sessions.json` 提取精确 `m-s-...` Endpoint ID 写入 `runtimes.provider_runtime_id`；Reconciler 结合 `sessions.json`、`runtimes` 表与 `colab sessions` 输出进行对账回收。

### ADR-04：UI/UX 与 A2UI 定位
- 主控制台（Overview / Jobs / Runtimes / Accounts / Usage / Artifacts / Logs）采用标准 **React + TypeScript + Vite + shadcn/ui + TanStack Router/Query** 保证确定性与高频 SSE 性能；
- 在 Phase 3.5 / Phase 4 引入 **A2UI（`@a2ui/react`）** 作为局部增强层，用于**模板动态结果渲染**与 **Agent 诊断/审批交互卡片**（将 shadcn/ui 注册为受信任 Catalog）。

---

## 4. 真实输出样本与安全验证记录

- CLI 真实输出样本已归档至 `poc/fixtures/`（`whoami.txt`、`usage.txt`、`sessions.txt`、`sessions_active.txt`、`new_cpu.txt`）。
- 实测账户余量与扣费监控：测试前后余额均为 `2540.23 compute units`，结束时 `Usage rate: 0.00/hr`、`Active assignments: 0`。
- 安全扫描验证（限定范围：本次扫描覆盖 `/dev/shm/colab-casa-run/`、`data/state/` 持久化 `HOME` 及 `data/logs/*.log`，特征模式为 `ya29.`、`1//`、`refresh_token`；不包含内存转储或内核级擦除证明）：
  - `/dev/shm/colab-casa-run/` 残留目录数：`0`；
  - `data/state/` 持久化 `HOME` 扫描命中：`0`；
  - `data/logs/*.log` 扫描命中：`0`。

---

## 5. 已知限制与 Phase 1 行动项

1. **输出解析契约**：`google-colab-cli 0.8.1` 的 `usage` / `sessions` 为人类可读文本（无 `--json` 参数），Phase 1 须为 `0.8.1` 固化正则解析器并配套 `poc/fixtures/` Golden 单测，升级 CLI 前必跑契约测试。
2. **远程模板依赖安装**：POC 的 `embedding-batch` 在远端用 `pip install -q sentence-transformers==3.4.1` 首次加载模型总耗时 44.75s；Phase 1/5 可进一步优化为 `uv pip install` + 明确 hash/版本锁文件。
3. **下一步**：基于本报告定稿正式项目文档（`PROJECT_PLAN.md`、`ARCHITECTURE.md`、`SECURITY.md`、`TEST_PLAN.md`、`AGENTS.md`），随后启动 Phase 1 正式 Control Plane 开发。

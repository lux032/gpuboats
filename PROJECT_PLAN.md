# Colab.casa 项目总规划（PROJECT_PLAN.md）

**文档版本：** v1.0（基于 Phase 0 POC 实测与最新 Stable/LTS 生态定稿）  
**制定日期：** 2026-12-13  
**项目名称：** Colab.casa（`colab.casa`）  
**项目性质：** 开源（建议 Apache-2.0）、自托管、AI Native GPU Compute Control Plane

---

## 1. 产品定位与差异化

### 1.1 核心定位
**Colab.casa** 是面向独立开发者、小型 AI 团队及 AI Harness（Antigravity、Claude Code、Codex、OpenCode 等）的自托管轻量化 GPU 算力控制平面。

- **职责边界**：AI Harness 负责智能规划、脚本编写与结果分析；**Colab.casa 负责确定性执行、异步队列状态机、CU 预算预检与尽力止损、产物与模板管理、异常恢复与已确认归属实例的自动回收**。
- **与官方 `googlecolab/colab-mcp` 的区别**：官方 `colab-mcp` 偏向连接浏览器交互式 Notebook 会话；Colab.casa 面向**无头批处理与自动化算力治理**，提供持久化任务状态、幂等提交、成本熔断、模板化模型运行（Embedding / Rerank / OCR / Whisper）与未来多 Provider 统一抽象。
- **明确不做**：可视化拖拽 DAG 工作流画布（不做 GPU 版 n8n）、自研大模型聊天平台、K8s 大规模集群调度、永久在线 Colab 生产 API 托管、多账号自动轮换绕过限制。

### 1.2 核心设计原则
1. **Agent First & Human Friendly**：API / CLI / FastMCP 与简洁 Web 控制台共用同一套 Service 层。
2. **Managed Runtime 默认模式**：显式管理 `new → upload → exec → download → stop` 生命周期，每一步可追踪、可取消、可核对。
3. **Lightweight & Self-Hosted**：无 Redis、无 Kubernetes、无外部消息队列，单容器/单 VM 即可运行。
4. **Template Native**：内置声明式模板系统，支持 Embedding、Rerank、OCR、Whisper 等高频场景一键参数化运行。
5. **Security & PQC First**：凭证加密托管与 `/dev/shm` tmpfs 隔离；传输层优先启用 TLS 1.3 与抗量子混合密钥交换（`X25519MLKEM768`，按连接逐段定义兼容/严格策略，详见 `SECURITY.md`）。

---

## 2. 技术栈规划（2026-12 最新 Stable / LTS 锁定）

下表严格区分各组件的当前验证状态（`功能已实测` / `已安装 wheel` / `计划选型`），避免将安装成功等同于完整功能验证：

| 层级 | 组件 | 目标版本（Stable / LTS） | 验证状态 | 选型依据 |
|---|---|---|---|---|
| **运行环境** | Debian / OpenSSL | Debian 13 (Trixie) / **OpenSSL 3.5 LTS**（`3.5.10`） | 功能已实测（`VM 290`） | OpenSSL 3.5 LTS 支持至 2030，原生支持 TLS 1.3 `X25519MLKEM768` |
| **后端语言** | CPython | **Python 3.15.3**（标准构建，非 free-threaded） | 功能已实测（`VM 290`） | Phase 0 全量依赖预编译 wheel 零编译通过；内置 OpenSSL 3.5.10 |
| **包与环境** | `uv` | `0.13.15+` | 功能已实测（`VM 290`） | 统一 Python 版本、锁定依赖、`uv tool` 隔离 `google-colab-cli` |
| **Web / ASGI** | FastAPI + Pydantic + Granian | `FastAPI 0.168.x` / `Pydantic 2.14.x` / **`Granian 2.8.x`** | 已安装 wheel（Phase 1 功能实测） | Rust ASGI 服务器，支持 3.15；单写进程 `workers=1` |
| **MCP Server** | FastMCP | **`FastMCP 4.2.x`** (`mcp 2.3.x`) | 已安装 wheel（Phase 4 功能实测） | Python MCP 主流框架，支持 stdio 与带鉴权 Streamable HTTP |
| **持久化存储** | SQLite (`aiosqlite`) | **`aiosqlite 0.22.x`**（WAL + `busy_timeout=5000`） | 功能已实测（`VM 290`） | Phase 0 压测 0.076s 零告警；保留抽象接口待 `pyturso` 1.0 后可选切换 |
| **安全与加密** | `cryptography` / `argon2-cffi` | `cryptography 51.x` / `argon2-cffi` | `cryptography` 已实测 / `argon2-cffi` 计划选型 | AES-256-GCM 凭证加密、Argon2id 密码哈希 |
| **Colab 执行层** | `google-colab-cli` + `keyrings.alt` | **`0.8.1`** + `5.0.2`（独立 `uv tool`） | 功能已实测（`VM 290`） | 官方 Apache-2.0 CLI，已实测 `--session`、CPU/T4、CU 余额与回收 |
| **反向代理 / TLS** | Caddy | **`Caddy 2.10+`**（Go 1.24+ `crypto/tls`） | 计划选型（Phase 1/3 部署实测） | 自动 HTTPS 且默认优先 TLS 1.3 `X25519MLKEM768` 混合密钥交换 |
| **前端运行时** | Node.js / Bun | **Node.js 26 LTS**（`26.15.x`）或 Bun 稳定版 | 计划选型（Phase 3 实测） | Active LTS，兼容 Vite 8 与 Tailwind v4 |
| **前端框架** | React + TypeScript + Vite | **React 19.3.x** + TypeScript 5.x + **Vite 8.x** | 计划选型（Phase 3 实测） | 现代高性能构建栈 |
| **UI 与状态** | Tailwind CSS + shadcn/ui + TanStack | **Tailwind CSS v4.3.x**（`@tailwindcss/vite`）+ shadcn/ui + **TanStack Router v1.172+** / **Query v5.108+** | 计划选型（Phase 3 实测） | CSS-first 配置（无 `tailwind.config.js`） |
| **Agent UI 增强** | A2UI | **`@a2ui/react`**（Phase 3.5/4 渐进引入） | 计划选型（API 待 Phase 3.5 实测） | 局部用于模板结果预览与 Agent 诊断交互卡片，复用 shadcn/ui Trusted Catalog |
| **质量护栏** | Ruff + ty + Tach + deptry + pytest | `Ruff 0.17.x` / `ty 1.4.x` / `Tach` / `deptry` / `pytest 9.2.x` + `Schemathesis` + `Playwright` | `ruff/ty/pytest` 已实测；其余 Phase 1-3 引入 | 确定性 CLI 门禁，在 `VM 290` 执行 |

---

## 3. 分阶段研发路线图

### Phase 0：技术可行性验证（✅ 已完成）
- 在独立隔离环境创建 `colab-casa-dev` 开发机并打零凭证快照 `clean-base`。
- 完成 Python 3.15.3 全依赖验证、`aiosqlite` vs `pyturso` 调度压测、无头 `oauth2` 加密托管、CPU 全生命周期、孤儿回收及 1 次受控 T4 GPU `embedding-batch` 实测（详见 `docs/POC_REPORT.md`）。

### Phase 1：核心 Control Plane 与 CLI MVP
- **目标**：通过 REST API 与 `colab-casa` CLI 稳定提交、追踪、取消、回收真实 Colab 计算任务。
- **交付内容**：
  - 正式工程骨架（`src/colab_casa/`），引入 `Tach` 强制模块边界与 `prek` 本地门禁。
  - SQLite (`aiosqlite` WAL) 正式迁移体系（`accounts` / `jobs` / `runtimes` / `job_events` / `artifacts` / `usage_snapshots` / `api_keys`）。
  - 单进程单写异步调度器（Granian `workers=1` + `flock` + `lease_epoch` 围栏 + 取消协议 + Reconciler）。
  - `ColabAdapter`（双目录隔离 + 管道层流式日志脱敏 + 0.8.1 输出解析器与 Golden 单测）+ `MockProvider`。
  - 单管理员登录（Argon2id）+ API Key 鉴权。
  - REST API `/api/v1/*` + SSE 实时日志流 + `colab-casa` CLI（支持 JSON 输出与 Exit Code）。

### Phase 2：可靠性加固与模板系统内核
- **目标**：长时间任务可靠运行、异常全自动止损、核心模型模板一键可用。
- **交付内容**：
  - 声明式模板引擎（`template.yaml` + JSON Schema 参数校验 + 预算预检 + 双端超时 + 依赖版本锁定）。
  - 首期内置模板：**`gpu-smoke-test`**、**`embedding-batch`**（支持 Qwen3-Embedding-0.6B / BGE-M3 / BGE-Small）、**`rerank-batch`**（BGE-Reranker-v2-m3）。
  - 周期性 `UsageSyncer` 与 `OrphanReconciler`、全局 CU 预算熔断开关、Artifact SHA256 校验与过期清理。
  - `Schemathesis` OpenAPI 自动 Fuzz 测试 + 故障注入回归测试。

### Phase 3：Web 管理控制台
- **目标**：提供媲美轻量化云控制台的人类监督与操作界面（参考 `fastapi/full-stack-fastapi-template` 与 `satnaing/shadcn-admin`）。
- **交付内容**：
  - 一级菜单：`Overview` / `Jobs` / `Templates` / `Runtimes` / `Accounts` / `Usage` / `Artifacts` / `Integrations` / `Settings`。
  - 模板表单自动由 `template.yaml` JSON Schema 渲染；实时 SSE 日志查看器；Light/Dark Mode + 中英文 i18n；Playwright E2E 验收。

### Phase 4：AI Harness 深度接入与 A2UI 增强
- **目标**：让 Antigravity / Claude Code / Codex 自主完成算力查询、模板提交、日志排查与成果回传。
- **交付内容**：
  - **FastMCP 4 Server**（本地 stdio + 远程带鉴权 Streamable HTTP），提供原子工具（`list_templates`、`run_template`、`submit_job`、`get_job_status`、`get_job_logs`、`cancel_job`、`download_artifact`、`get_usage` 等）。
  - 官方 Agent Skill（`skills/colab-casa-operator/SKILL.md`）与接入指引。
  - **A2UI（`@a2ui/react`）局部增强**：在模板结果页与失败诊断面板接入声明式 A2UI 渲染层（具体组件符号在 Phase 3.5 按官方最新文档核实），将 shadcn/ui 组件注册为 Trusted Catalog，所有消耗资源的交互动作须经服务端鉴权、预算校验与人类显式确认。

### Phase 5：扩展模板与对象存储
- 新增模板：`whisper-transcription`、`ocr-pdf-parsing`、`embedding-benchmark`、`content-clustering`、Checkpoint 断点续传。
- 存储层扩展：支持 S3 兼容存储 / Cloudflare R2。

### Phase 6：多 Provider 扩展
- 在 Colab Provider 长期稳定后，基于同一 `ComputeProvider` 抽象按需扩展 Local GPU、RunPod、Modal、Vast.ai。

---

## 4. 开源参考与合规借鉴边界

| 参考项目 | 许可证 | 借鉴方向 | 边界 |
|---|---|---|---|
| `googlecolab/google-colab-cli` | Apache-2.0 | 首期 Colab 执行底座 | 通过 `uv tool` 子进程集成，锁定版本，不魔改私有协议 |
| `dstackai/dstack` | MPL-2.0 | Provider 抽象与声明式 YAML 任务规范 | 仅借鉴架构设计，不复制源码 |
| `gpustack/gpustack` | Apache-2.0 | GPU 监控视图与 Embedding/Rerank 模板 UX | 仅借鉴产品信息架构 |
| `fastapi/full-stack-fastapi-template` | MIT | FastAPI + OpenAPI TS Client + React/Vite/TanStack 骨架 | 按需裁剪，去掉 PG/Traefik |
| `satnaing/shadcn-admin` | MIT | 控制台布局、暗色模式与表格交互 | 参考 UI 组件组织 |
| `scarletkc/colab-playground` | 开源参考 | Colab 预算护栏与账号生命周期边界 | 仅参考设计思路 |

---

## 5. 部署与备份策略

- **部署形态**：提供 Docker Compose（内含 `colab-casa` 应用容器 + 可选 `Caddy 2.10+` TLS 1.3 PQC 反代容器）及 Debian 13 原生 `systemd` 部署脚本。
- **一致性备份**：SQLite 必须使用 `sqlite3 .backup` 或在线 Backup API 进行一致性快照，严禁运行时直接 `cp` 正在写入的 WAL 数据库文件；加密主密钥与密文库分离备份。

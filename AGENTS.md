# GPU.Boats 开发 Agent 工程契约（AGENTS.md）

本文件面向参与 **GPU.Boats** 开发的 AI Coding Agent（Antigravity、Claude Code、Codex 等）。在编写或修改任何代码前，必须严格遵守以下经过 Phase 0 实测验证的工程约束，避免 API 幻觉与架构退化。

---

## 1. 开发与测试环境隔离红线

- **禁止污染本地宿主机**：所有依赖安装、测试运行、服务启动与 Colab 授权验证，**应在隔离的开发虚拟机或容器（如 `gpu-boats-dev` VM）上执行**。
- 本地工作区仅用于源码编辑、Git 版本控制与向隔离开发机同步（`rsync`）。
- 严禁修改宿主机防火墙、网络配置或受保护文件；严禁在开发机中给运行用户赋 `docker` 组权限。

---

## 2. 锁定技术栈与防幻觉 API 速查（2026-12 实测）

### 2.1 Python 3.15.3 & 工具链
- 运行时锁定 **`>=3.15.3,<3.16`**（标准构建，非 free-threaded），使用 `uv` 管理。
- 质量门禁命令（修改代码后必跑，0 错误才可提交）：
  ```bash
  uv run ruff check src tests
  uv run ty check src tests
  uv run pytest -v
  ```
- **类型检查注意**：在实测工具链（`ty 1.4.0` + Python 3.15.3）下，`@contextmanager` 标注返回 `Iterator[T]` 会触发 `warning[deprecated]` 诊断，请统一标注 `collections.abc.Generator[T]`。

### 2.2 数据库（`aiosqlite 0.22.x` WAL）
- 生产默认采用单写进程（`Granian --workers 1`）+ `flock` 互斥锁 + `aiosqlite`（开启 `PRAGMA journal_mode=WAL; busy_timeout=5000; foreign_keys=ON;`）。
- **游标关闭规范**：所有执行 `RETURNING` 或 `SELECT` 的游标，在 `fetchone()`/`fetchall()` 之后**必须显式 `await cur.close()` 再 `await conn.commit()`**（确保未来兼容 `pyturso` 引擎）。
- **禁止 f-string 拼 SQL**：一律使用静态参数化 SQL，通过 `COALESCE` 处理可选更新字段。

### 2.3 FastAPI `0.168.x` + Granian `2.8.x` + FastMCP `4.2.x`
- Granian 启动命令：`granian --interface asgi --workers 1 --host 127.0.0.1 --port 8000 gpu_boats.app:app`（单写模式严禁擅自调大 `--workers`）。
- FastMCP 4 用法：本地 `stdio` MCP 作为独立转发进程经 REST API 调用 Control Plane（严禁在 stdio MCP 进程内重复启动调度器）；工具必须原子非阻塞，严禁在工具内阻塞等待长时间 GPU 计算。

### 2.4 `google-colab-cli 0.8.1` 实测用法（禁止臆造参数）
- 必须安装在独立 `uv tool` 环境：`uv tool install --with keyrings.alt google-colab-cli==0.8.1`。
- **真实子命令与参数**：
  - `colab --auth oauth2 whoami` / `usage` / `sessions`
  - `colab --auth oauth2 new --session <name> [--gpu T4|L4|G4|A100|H100] [--high-mem]`
  - `colab --auth oauth2 upload --session <name> <local_path> <remote_path>`
  - `colab --auth oauth2 exec --session <name> --file <local_script.py> --timeout <idle_sec> [--env K=V]`
  - `colab --auth oauth2 download --session <name> <remote_path> <local_path>`
  - `colab --auth oauth2 stop --session <name_or_m-s-endpoint>`
- **实测避坑**：
  - `colab_cli/state.py` 硬编码将 `sessions.json` 存在 `$HOME/.config/colab-cli/sessions.json`，而 `keyrings.alt` 读 `$XDG_DATA_HOME/python_keyring/keyring_pass.cfg`。
  - 必须保持 **`$HOME` 按账号持久化（零 token）**、**`$XDG_DATA_HOME` 指向 `/dev/shm` tmpfs 并在调用后立即加密回写与清除**。
  - `colab` 0.8.1 **没有 `--version` 选项**（应使用 `colab version`），且 `usage` / `sessions` **没有 `--json` 选项**，必须通过已测试的解析器解析。

### 2.5 前端栈（Phase 3+）
- Node.js 26 LTS + React 19.3 + Vite 8 + **Tailwind CSS v4.3**（使用 `@tailwindcss/vite` 插件与 CSS-first `@import "tailwindcss";`，**不要创建旧式 `tailwind.config.js`**）+ shadcn/ui + TanStack Router/Query + `@a2ui/react`（Phase 3.5/4 局部增强）。

---

## 3. 不可违背的架构与安全红线

1. **禁止绕过 Service 层**：REST API、CLI、FastMCP 必须调用统一的 `services` 层，禁止各自重复实现业务逻辑或直接调用 `ColabAdapter`。
2. **禁止 `shell=True`**：所有后台与 Provider 子进程必须使用 `asyncio.create_subprocess_exec` 参数列表并开启 `start_new_session=True`；交互式 CLI 存在两项明确受控例外：`gpu-boats accounts auth` 保留终端控制以读取用户粘贴的 OAuth 授权码，`gpu-boats up` 使用 `subprocess.Popen(..., start_new_session=True)` 并在收到 `SIGINT`/`SIGTERM`/`KeyboardInterrupt` 时向子进程组转发 `SIGTERM`（超时 10s 后升级 `SIGKILL`）。
3. **日志必须先脱敏再落盘**：严禁将未经过 `LogSanitizer` 过滤的子进程输出写入磁盘。
4. **凭证严禁入库或入日志**：OAuth Token 只能以 AES-256-GCM 密文存于独立 vault，严禁写入 SQLite、`job_events`、API 响应或前端。
5. **TLS 1.3 PQC 不得降级**：严禁在 `httpx` 或 `ssl` 中禁用证书校验（`verify=False`）或人为限制禁用 `X25519MLKEM768`。
6. **禁止在自动化测试中无限制调用真实 GPU**：默认走 `MockProvider`；真实 GPU 烟测必须受单次硬熔断保护并自动校验释放。

---

## 4. 变更与 Review 工作流

1. 每次改动聚焦单一职责模块，先补单测再写/改实现。
2. 改动完成后在 `VM 290` 运行 `ruff` + `ty` + `pytest`（Phase 1+ 含 `tach` + `deptry`）。
3. 重大架构改动或阶段里程碑完成后，必须使用独立第二模型（`codex` / `pi-review` / `zcode-review`）执行只读 Review，核实所有 P0/P1 发现后再提交。

# AI Harness One-Shot Deployment Prompt / AI 助手全自动部署提示词

Want **Antigravity**, **Claude Code**, **Codex**, **OpenCode**, or **Cursor** to install and verify GPU.Boats on your VPS for you? Copy either prompt below, fill in the 3 lines at the top (or leave them blank so the AI asks you), and send it to your AI coding harness.

- Raw English prompt: [`https://gpu.boats/deploy-prompt.md`](https://gpu.boats/deploy-prompt.md) (or `site/public/deploy-prompt.md`)
- Raw Chinese prompt: [`https://gpu.boats/deploy-prompt.zh.md`](https://gpu.boats/deploy-prompt.zh.md) (or `site/public/deploy-prompt.zh.md`)
- Companion VPS one-click script: [`install.sh`](../install.sh) (`https://gpu.boats/install.sh`)

---

## 中文提示词（直接复制粘贴给 AI 编程助手）

````markdown
请帮我在 Linux VPS（或本机）上安全安装并验证 **GPU.Boats**（自托管 GPU 算力编排与 Scale-to-Zero 按需模型控制平面）。

### 我提供的部署信息（未填项请你先简短向我确认）
- **部署目标**：`<填写 SSH 连接方式，如 ssh root@1.2.3.4 / ssh my-vps，或填 "本机">`
- **访问方式**：`<填写已解析到该 VPS 的域名，如 gpu.example.com；若暂无域名请填 "无域名，用安全 SSH 隧道">`
- **初始运行模式**：`<默认 colab（真实云端算力）；如果只想 0 费用体验填 mock>`
- **是否顺手帮我配置本机 AI 助手 MCP（FastMCP 4）**：`<可选：是 / 暂不需要>`

### 必须遵守的安全与架构硬性红线
1. **单写架构不可篡改**：GPU.Boats 采用 SQLite WAL 单写进程（`Granian --workers 1` + `flock`），严禁调大 `--workers` 或多实例共挂同一 `/data` 卷。
2. **绝不向公网裸奔明文 HTTP 登录**：
   - 有域名时：通过 `compose.yaml` 内置 Caddy 2.10+ 自动签发 HTTPS（TLS 1.3 + `X25519MLKEM768`），`.env` 中 `GPU_BOATS_ALLOWED_ORIGINS=https://<域名>`、`GPU_BOATS_COOKIE_SECURE=always`、`GPU_BOATS_ALLOW_INSECURE_HTTP_AUTH=false`。
   - 无域名时：仅允许通过 `compose.override.yaml` 将容器 `8000` 端口绑定到 **`127.0.0.1:8000`**（仅启动 `gpu-boats` 服务，不启动 Caddy），用户从本机通过 `ssh -N -L 8000:127.0.0.1:8000` 访问，绝不监听 `0.0.0.0:8000` 对公网开放。
3. **合法配置枚举防踩坑**：`GPU_BOATS_COOKIE_SECURE` 只允许 `always` / `auto` / `never`（切勿写 `true`/`false`）；保持 `GPU_BOATS_ALTCHA_ENABLED=true`；`.env` 权限必须为 `0600`。
4. **绝不泄露敏感凭据**：严禁在对话日志里回显 `/data/.setup_token` 明文、管理员密码、API Key 或云平台密钥；不要把任何凭据写入 Git。
5. **仓库回退策略**：优先克隆 `https://github.com/web-casa/gpuboats.git`，若返回 404 则自动回退至 `https://github.com/web-casa/colabcasa.git`。

### 请按以下 5 步执行（写操作前先报计划让我确认）
1. **只读环境预检**：确认我未填写的参数；检查目标主机 OS、内存/Swap（<2 GB 无 Swap 时提醒加 Swap）、可用磁盘、Docker/Compose；有域名时检查 80/443 端口与 DNS A 记录。
2. **确认部署计划**：汇报预检结果、安装目录（默认 `/opt/gpu-boats`）与访问模式，等我确认后再动手。
3. **执行部署**：优先下载并审阅 `install.sh`（`https://gpu.boats/install.sh` 或仓库根目录）以非交互参数执行（目录内已存在 `.env` 时会自动保留配置并转入含 SQLite 备份的 `--upgrade` 安全升级，除非显式传 `--overwrite-env`）：
   - 有域名：`bash install.sh --domain <域名> --mode <colab|mock> --install-docker --yes`
   - 无域名：`bash install.sh --local-tunnel --mode <colab|mock> --install-docker --yes`
4. **端到端验收**：检查 `docker compose ps` (`healthy`)、`/healthz` HTTP 200、`/api/v1/auth/status`，有域名时用 `openssl s_client` 验证 TLS 1.3 证书链。
5. **安全交付清单**：给出控制台地址（或 `ssh -N -L 8000:127.0.0.1:8000 ...` 命令）、读取一次性令牌命令 `docker exec gpu-boats cat /data/.setup_token`（不要替我打印明文）、Colab 授权命令与升级命令；如我需要配置 MCP，待我在网页签发最小权限密钥后再写入配置。
````

---

## English Prompt (Copy & Paste to Your AI Coding Harness)

````markdown
Please securely install, configure, and verify **GPU.Boats** (self-hosted GPU compute control plane & Scale-to-Zero model serving platform) on my Linux VPS (or local machine).

### My Deployment Parameters (ask me briefly for anything left blank)
- **Target Host**: `<SSH target like "ssh root@1.2.3.4" / "ssh my-vps", or "local machine">`
- **Access Mode**: `<domain pointing to this VPS e.g. gpu.example.com, OR "no domain — use safe SSH tunnel">`
- **Initial Provider Mode**: `<default: colab (live GPU clouds); use mock for 0-CU evaluation>`
- **Also configure local AI Harness MCP (`FastMCP 4`)?**: `<optional: yes / later>`

### Mandatory Security & Architecture Guardrails
1. **Preserve Single-Writer SQLite WAL**: GPU.Boats runs `Granian --workers 1` + `flock`. Never increase `--workers` or mount `/data` across multiple writers.
2. **Never Expose Plaintext HTTP Auth to the Public Internet**:
   - **Domain mode**: Run the full `compose.yaml` stack with Caddy 2.10+ (automatic HTTPS, TLS 1.3 preferring post-quantum `X25519MLKEM768`). Set `GPU_BOATS_ALLOWED_ORIGINS=https://<domain>`, `GPU_BOATS_COOKIE_SECURE=always`, and `GPU_BOATS_ALLOW_INSECURE_HTTP_AUTH=false`.
   - **No-domain mode**: Bind port `8000` strictly to **`127.0.0.1:8000`** via `compose.override.yaml` and run only the `gpu-boats` service (no Caddy). Access exclusively via local `ssh -N -L 8000:127.0.0.1:8000`—never expose `0.0.0.0:8000` publicly.
3. **Valid Configuration Values**: `GPU_BOATS_COOKIE_SECURE` only accepts `always`, `auto`, or `never` (never `true`/`false`); keep `GPU_BOATS_ALTCHA_ENABLED=true`; set `.env` permissions to `0600`.
4. **Zero Secret Leakage**: Never print `/data/.setup_token`, passwords, API keys, or cloud credentials in chat output or commit them to Git.
5. **Repository Fallback**: Try `https://github.com/web-casa/gpuboats.git` first; if it returns 404, automatically fall back to `https://github.com/web-casa/colabcasa.git`.

### Execute in 5 Structured Steps (Confirm Before Write Actions)
1. **Read-Only Preflight**: Clarify missing parameters; check OS, RAM/swap (warn if <2 GB RAM without swap), disk space, Docker Engine & Compose v2; in domain mode, check ports 80/443 and DNS A record.
2. **Confirm Plan**: Report preflight results, target directory (default `/opt/gpu-boats`), and access mode, then ask for confirmation before making changes.
3. **Deploy**: Prefer downloading/inspecting `install.sh` (`https://gpu.boats/install.sh` or repo root) and running non-interactively (re-running on an existing `.env` preserves config and switches to safe `--upgrade` with SQLite backup unless `--overwrite-env` is passed):
   - Domain mode: `bash install.sh --domain <domain> --mode <colab|mock> --install-docker --yes`
   - Tunnel mode: `bash install.sh --local-tunnel --mode <colab|mock> --install-docker --yes`
4. **End-to-End Verification**: Confirm `docker compose ps` (`healthy`), `/healthz` HTTP 200, `/api/v1/auth/status`, and `openssl s_client` TLS 1.3 verification in domain mode.
5. **Safe Handover**: Return console URL (or `ssh -N -L 8000:127.0.0.1:8000 ...` tunnel command), the command `docker exec gpu-boats cat /data/.setup_token` (do not print the token yourself), Colab OAuth command, and `--upgrade` command; if MCP setup was requested, wait for me to mint a scoped API key before configuring `gpu-boats mcp serve`.
````

---
title: "01. 安装部署与首次安全初始化"
description: "Docker Compose + Caddy 抗量子 TLS 1.3 生产部署与 Zero-Docker uv 本机快速启动指南。"
lang: "zh"
slugKey: "installation"
chapter: "01"
updated: "2026-12-16"
---

# 01. 安装部署与首次安全初始化

本指南提供四种由简到繁的部署方式：**VPS 一键脚本（新手首选）**、**让 AI 编程助手代部署（复制提示词即可）**、**手工 Docker Compose + Caddy** 以及 **Zero-Docker `uv` 本机快速体验**。

---

## 方式 0（最省心）：VPS 一键安装脚本 `install.sh`

如果你对 Linux / Docker 不熟悉，只需要登录到一台干净的 Linux VPS（Debian / Ubuntu / Rocky / CentOS 等），执行一行命令即可进入中文交互式向导：

```bash
# 下载并审阅后运行（推荐）
curl -fsSLO https://gpu.boats/install.sh
bash install.sh

# 或一步直跑（自动读取 /dev/tty 交互）
curl -fsSL https://gpu.boats/install.sh | bash
```

> **TIP**
>
> `https://gpu.boats/install.sh` 与仓库根目录 [`install.sh`](https://github.com/web-casa/gpuboats/blob/main/install.sh) 内容完全一致；建议先运行 `bash install.sh --dry-run --domain gpu.example.com --yes` 预览环境检查与 `.env` 计划再正式启动。

**一键脚本自动为你处理以下全部防呆检查**：
1. 自动检查内存与磁盘（内存低于 2 GB 且无 Swap 时主动给出 2 GB Swap 命令防构建 OOM）；
2. 自动检测并按需安装官方 Docker Engine & Compose v2；
3. 支持 **双访问模式**：
   - **我有域名（推荐）**：自动检测 `80`/`443` 端口冲突与 DNS A 记录，写入严格对齐的 `.env`（`0600` 权限）并由 Caddy 自动签发 TLS 1.3 + `X25519MLKEM768` 抗量子证书；
   - **暂时没有域名**：自动切入 **安全 SSH 隧道模式**（仅绑定 `127.0.0.1:8000`，绝不向公网裸奔明文 HTTP），安装结束直接给出复制到自己电脑终端即可打开的 `ssh -N -L` 命令。
4. **日常运维、幂等防覆盖与无损升级**：对已存在 `.env` 的目录重复执行 `install.sh`（含 `--yes`）默认保留原配置并自动转入安全 `--upgrade`，仅在显式加 `--overwrite-env` 时才先保存 `0600` `.env.bak.<时间>` 备份再重建；`--upgrade` 在容器运行时做在线 SQLite WAL 快照、容器停止时通过 `/data` 卷执行一致性离线备份，备份失败则直接中止升级。同时内置 `--dry-run`、`--status` 与 `--uninstall`（默认保留 `/data` 卷与 `master.key`）：
   ```bash
   # 非交互一键部署（有域名）
   bash install.sh --domain gpu.example.com --mode colab --install-docker --yes

   # 非交互一键部署（无域名安全 SSH 隧道 + 0 费用 mock 体验）
   bash install.sh --local-tunnel --mode mock --install-docker --yes

   # 日后一键在线备份并升级
   bash /opt/gpu-boats/install.sh --upgrade
   ```

---

## 方式 0.5（让 AI 帮你装）：AI Harness 全自动部署提示词

如果你平时使用 **Antigravity**、**Claude Code**、**Codex**、**OpenCode** 或 **Cursor**，直接点击右上角 **「复制」** 把下面这段提示词发给 AI（也可直接下载纯文本：[deploy-prompt.zh.md](/deploy-prompt.zh.md)），填上最前面 3 行信息（或留空让 AI 提问），它就会严格按照安全红线帮你预检、确认、安装并验收：

```markdown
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
   - 无域名时：仅允许通过 `compose.override.yaml` 将容器 `8000` 端口绑定到 `127.0.0.1:8000`（仅启动 `gpu-boats` 服务，不启动 Caddy），用户从本机通过 `ssh -N -L 8000:127.0.0.1:8000` 访问，绝不监听 `0.0.0.0:8000` 对公网开放。
3. **合法配置枚举防踩坑**：`GPU_BOATS_COOKIE_SECURE` 只允许 `always` / `auto` / `never`（切勿写 `true`/`false`）；保持 `GPU_BOATS_ALTCHA_ENABLED=true`；`.env` 权限必须为 `0600`。
4. **绝不泄露敏感凭据**：严禁在对话日志里回显 `/data/.setup_token` 明文、管理员密码、API Key 或云平台密钥；不要把任何凭据写入 Git。
5. **仓库回退策略**：优先克隆 `https://github.com/web-casa/gpuboats.git`，若返回 404 则自动回退至 `https://github.com/web-casa/colabcasa.git`。

### 请按以下 5 步执行（写操作前先报计划让我确认）
1. **只读环境预检**：确认我未填写的参数；检查目标主机 OS、内存/Swap（<2 GB 无 Swap 时提醒加 Swap）、可用磁盘、Docker/Compose；有域名时检查 80/443 端口与 DNS A 记录。
2. **确认部署计划**：汇报预检结果、安装目录（默认 `/opt/gpu-boats`）与访问模式，等我确认后再动手。
3. **执行部署**：优先下载并审阅 `install.sh`（`https://gpu.boats/install.sh` 或仓库根目录）以非交互参数执行：
   - 有域名：`bash install.sh --domain <域名> --mode <colab|mock> --install-docker --yes`
   - 无域名：`bash install.sh --local-tunnel --mode <colab|mock> --install-docker --yes`
4. **端到端验收**：检查 `docker compose ps` (`healthy`)、`/healthz` HTTP 200、`/api/v1/auth/status`，有域名时用 `openssl s_client` 验证 TLS 1.3 证书链。
5. **安全交付清单**：给出控制台地址（或 `ssh -N -L 8000:127.0.0.1:8000 ...` 命令）、读取一次性令牌命令 `docker exec gpu-boats cat /data/.setup_token`（不要替我打印明文）、Colab 授权命令与升级命令；如我需要配置 MCP，待我在网页签发最小权限密钥后再写入配置。
```

---

## 环境要求

| 项目 | 生产环境（Docker Compose） | 本机零容器（Zero-Docker） |
| :--- | :--- | :--- |
| 操作系统 | Linux（Debian 13 / Ubuntu 24.04 等） | Linux / macOS |
| 容器或运行时 | Docker Engine 27+ & Compose v2/v5 | `uv` + Python `3.15.3` + Node.js `26 LTS`（源码构建前端） |
| 推荐资源 | 2 vCPU / 2 GB RAM / 20 GB 磁盘 | 2 vCPU / 2 GB RAM |
| 公网证书 | 80 & 443 端口（Caddy 自动签发 Let's Encrypt + TLS 1.3 PQC） | 默认仅监听 `127.0.0.1:8000` |

> **IMPORTANT**
> 
> GPU.Boats 控制平面采用 **SQLite WAL 单写进程架构**（`Granian --workers 1` + `flock` 互斥锁）。请勿手动调大 `--workers` 数量或在同一 `/data` 卷上启动多个写入实例。

---

## 方式 A：Docker Compose + Caddy 生产部署（推荐）

默认 `compose.yaml` 编排了两个服务：`gpu-boats`（非 root 用户 `boats`, UID `10001`）与 `caddy:2.10-alpine`（自动启用 TLS 1.3 并优先协商 **`X25519MLKEM768`** 后量子混合密钥交换）。

### 第 1 步：克隆仓库并准备 `.env`

```bash
git clone https://github.com/web-casa/gpuboats.git
cd gpuboats
cp .env.example .env
chmod 600 .env
```

编辑 `.env`，重点核对以下核心参数：

```ini
# 你的访问域名（Caddy 将自动申请 HTTPS 证书）
GPU_BOATS_DOMAIN=gpu.example.com

# 与访问域名严格保持一致（否则登录与写请求会触发 CSRF Origin 403！）
GPU_BOATS_ALLOWED_ORIGINS=https://gpu.example.com

# 生产运行模式：真实调度选 colab；无显卡演练选 mock
GPU_BOATS_PROVIDER_MODE=colab

# 强烈建议保留默认安全配置
GPU_BOATS_ALTCHA_ENABLED=true
GPU_BOATS_COOKIE_SECURE=always
GPU_BOATS_ALLOW_INSECURE_HTTP_AUTH=false
GPU_BOATS_TRUST_PROXY_HEADERS=true
GPU_BOATS_TRUSTED_PROXY_CIDRS=172.30.99.2/32

# 可选：首次冷启自动创建管理员（仅当数据库尚无用户时生效一次，重启不会覆盖）
# GPU_BOATS_ADMIN_USERNAME=admin
# GPU_BOATS_ADMIN_PASSWORD=请使用至少10位高强度密码

# 产物存储后端：local（默认，存于 /data 卷）或 s3（详见第 06 章）
GPU_BOATS_ARTIFACT_BACKEND=local
```

> **WARNING**
> 
> **两个最容易踩坑的配置项**：
> 1. **`GPU_BOATS_ALLOWED_ORIGINS` 必须与浏览器实际访问的 `https://<域名>` 完全一致**（含协议与非标准端口），否则登录或点击按钮会返回 `403 CSRF_FAILED`（`Origin header does not match allowed application origin`）。
> 2. **`GPU_BOATS_COOKIE_SECURE` 的合法枚举值仅为 `always` / `auto` / `never`**（不要填 `true`/`false`），公网 HTTPS 部署请保持 `always`。

### 第 2 步：构建并启动服务

```bash
docker compose up -d --build
docker compose ps
```

当 `gpu-boats` 状态变为 **`Up ... (healthy)`** 时，即表示控制平面、前端静态资源与内置数据库迁移均已就绪。

### 第 3 步：验证 TLS 1.3 后量子加密握手（可选）

使用 OpenSSL 3.5+ 客户端验证 Caddy 边缘网关是否已启用 TLS 1.3 与 `X25519MLKEM768`：

```bash
openssl s_client -connect gpu.example.com:443 -servername gpu.example.com \
  -verify_return_error -verify_hostname gpu.example.com </dev/null 2>&1 \
  | grep -E "Verify return code|Protocol|Cipher|Negotiated TLS1.3 group"
```

预期输出包含 `Protocol : TLSv1.3`、`Negotiated TLS1.3 group: X25519MLKEM768` 与 `Verify return code: 0 (ok)`。

---

## 方式 B：Zero-Docker 本机零容器快速体验

如果你不想安装 Docker，只需安装 [`uv`](https://docs.astral.sh/uv/) 与 Node.js 26 LTS，即可从源码构建前端并单命令拉起完整控制台：

```bash
git clone https://github.com/web-casa/gpuboats.git
cd gpuboats

# 1. 构建前端控制台静态产物（源码检出首次必跑；未构建时访问首页将返回 404）
(cd web && npm ci --no-audit --no-fund && npm run build)

# 2. 安装锁定运行时依赖（不含开发工具）
uv sync --python 3.15.3 --locked --no-dev

# 3. 环境自检（检查 Python 3.15.3、/dev/shm、OpenSSH、各平台 CLI、前端产物）
uv run --no-dev gpu-boats doctor

# 4. 启动本地控制台（演示体验可用 mock，真实使用 Google Colab 用 colab）
uv run --no-dev gpu-boats up --provider-mode mock --host 127.0.0.1 --port 8000 --no-open
```

- **如需对接云平台 CLI / SDK**，请按 `gpu-boats doctor` 提示安装对应依赖：
  ```bash
  uv tool install --python 3.15.3 --with keyrings.alt==5.0.2 google-colab-cli==0.8.1
  uv tool install --python 3.15.3 compshare-cli==0.5.9
  uv tool install --python 3.15.3 kaggle==2.2.5
  ```
  （Docker 生产镜像已默认预装并锁定以上全部 CLI 及 Modal SDK 独立虚拟环境。）
- **如果你在远程 Linux 服务器上以 Zero-Docker 启动**：`gpu-boats up` 默认仅绑定 `127.0.0.1:8000`（防止无 TLS 暴露明文认证）。请在本机通过 SSH 端口转发安全访问，不要直接暴露 `0.0.0.0:8000` 到公网：
  ```bash
  ssh -N -L 8000:127.0.0.1:8000 your-user@your-server
  # 随后在本地浏览器打开 http://127.0.0.1:8000
  ```

---

## 首次安全初始化与登录

### 1. 读取一次性 Setup Token

为防止公网部署后被陌生人抢注首位管理员，如果 `.env` 中未预设 `GPU_BOATS_ADMIN_USERNAME/PASSWORD`，服务首次启动会自动生成高熵一次性令牌并写入权限为 `0600` 的 `/data/.setup_token` 文件（**绝不打印明文令牌到服务端日志或 stdout**，初始化成功后自动销毁）：

```bash
# Docker 部署读取方式
docker exec gpu-boats cat /data/.setup_token

# Zero-Docker 本机读取方式（默认数据目录 ~/.local/share/gpu-boats）
cat ~/.local/share/gpu-boats/.setup_token
```

### 2. 完成首次安全初始化向导

在浏览器打开你的控制台地址（例如 `https://gpu.example.com`）：

1. 页面会自动在浏览器本地完成纯自托管 **ALTCHA PoW** 人机安全验证（无第三方云端依赖，通常 200ms–600ms 完成）。
2. 粘贴上一步获取的 `gb_setup_...` 令牌，设置管理员用户名、显示名称以及至少 **10 位** 高强度密码。
3. 点击 **「创建管理员并进入控制台」**。后台会使用 Argon2id 哈希存库、自动销毁 `.setup_token` 并签发 `HttpOnly` 会话 Cookie。

![首次安全初始化向导（含 ALTCHA PoW 验证）](/screenshots/zh/01-setup-wizard.png)

### 3. 日常账号密码登录

初始化完成后，管理员与团队成员均通过标准登录页进入工作台。登录页同样受到自托管 ALTCHA PoW、IP + 账号双维度防爆破限流与 CSRF Origin 校验保护：

![账号密码登录页与 ALTCHA 人机校验](/screenshots/zh/01-login-altcha.png)

> **TIP**
> 
> 勾选 **「记住此设备」** 默认保持登录 7 天（可通过 `.env` 中 `GPU_BOATS_SESSION_TTL_HOURS` 调整）。如需随时强制踢出所有设备，可在右上角用户菜单或 [06 团队与安全](/zh/docs/team-security/) 中一键 **「全部设备下线」**。

---

## 完整 `.env` 环境变量参考

所有控制平面配置均使用 `GPU_BOATS_` 前缀（完整模板见仓库 [`.env.example`](https://github.com/web-casa/gpuboats/blob/main/.env.example)）：

| 环境变量 | 默认值 / 示例 | 合法取值与作用说明 |
| :--- | :--- | :--- |
| `GPU_BOATS_DOMAIN` | `gpu.boats` | Caddy 对外服务的公网域名（自动签发 Let's Encrypt 证书） |
| `GPU_BOATS_PROVIDER_MODE` | `colab` | `colab`（真实云端调度）或 `mock`（零费用本地演练） |
| `GPU_BOATS_BOOTSTRAP_API_KEY` | *(留空)* | 可选高熵初始化管理员 Bearer Key（`gb_boot0000_...`），供自动化 CLI/MCP 接入 |
| `GPU_BOATS_ALTCHA_ENABLED` | `true` | 开启登录与初始化页纯本地 Web Worker ALTCHA SHA-256 PoW 校验 |
| `GPU_BOATS_SESSION_TTL_HOURS` | `168` | 勾选「记住此设备」时的浏览器会话有效期（小时） |
| `GPU_BOATS_COOKIE_SECURE` | `always` | 仅限枚举 `always` / `auto` / `never`；公网 HTTPS 保持 `always` |
| `GPU_BOATS_ALLOW_INSECURE_HTTP_AUTH` | `false` | 生产环境必须保持 `false`，禁止明文 HTTP 登录认证 |
| `GPU_BOATS_TRUST_PROXY_HEADERS` | `true` | 仅信任来自 `GPU_BOATS_TRUSTED_PROXY_CIDRS` 的 `X-Forwarded-*` 请求头 |
| `GPU_BOATS_TRUSTED_PROXY_CIDRS` | `172.30.99.2/32` | 允许透传真实客户端 IP 的反向代理网段（对应 `compose.yaml` 中 Caddy 固定网桥 IP） |
| `GPU_BOATS_ALLOWED_ORIGINS` | `https://gpu.boats` | 严格允许的浏览器 `Origin`（防止跨站 CSRF） |
| `GPU_BOATS_ADMIN_USERNAME` | *(未设置)* | 可选首次无交互管理员用户名（需与密码同配；库内已有用户后忽略，建议启动后移除） |
| `GPU_BOATS_ADMIN_PASSWORD` | *(未设置)* | 可选首次无交互管理员密码（≥10 位） |
| `GPU_BOATS_GPU_KILL_SWITCH` | `false` | 启动期全局熔断开关；设为 `true` 后拒绝一切新 GPU 分配与端点唤醒（`503 GPU_KILL_SWITCH_ACTIVE`） |
| `GPU_BOATS_ALLOW_PRIVATE_WEBHOOKS` | `false` | 内网联调时放行私网 Webhook（云厂商 IMDS 元数据仍永久封禁） |
| `GPU_BOATS_WEBHOOK_TIMEOUT_SECONDS` | `10.0` | 单次 Webhook 投递 HTTP 超时时间（秒） |
| `GPU_BOATS_MAX_WARM_ENDPOINTS_PER_ACCOUNT` | `1` | 单个算力账号同时允许的非休眠按需端点上限 |
| `GPU_BOATS_MAX_TOTAL_WARM_ENDPOINTS` | `2` | 全局同时允许的非休眠按需端点上限 |
| `GPU_BOATS_MAX_ARTIFACT_BYTES` | `52428800` | 单个上传/下载产物文件最大字节数（默认 `50 MiB`） |
| `GPU_BOATS_ARTIFACT_BACKEND` | `local` | `local`（本地 `/data/artifacts`）或 `s3`（AWS S3 / Cloudflare R2 / HTTPS MinIO） |
| `GPU_BOATS_S3_ENDPOINT_URL` | *(留空)* | 官方 AWS S3 必须留空；R2 或自建 MinIO 填写完整 HTTPS 地址 |
| `GPU_BOATS_S3_BUCKET` | *(未设置)* | 目标对象存储 Bucket 名称 |
| `GPU_BOATS_S3_REGION` | `auto` | 存储区域（Cloudflare R2 填 `auto`，AWS/MinIO 如 `us-east-1`） |
| `GPU_BOATS_S3_PREFIX` | `gpu-boats/` | 桶内对象路径前缀 |
| `GPU_BOATS_S3_ACCESS_KEY_ID` | *(未设置)* | S3 / R2 Access Key ID |
| `GPU_BOATS_S3_SECRET_ACCESS_KEY` | *(未设置)* | S3 / R2 Secret Access Key |

---

## 生产版本升级与安全回滚

升级前请先记录当前版本提交号并执行一次 **SQLite 在线快照备份**（切勿在运行期间直接 `cp gpu_boats.db`）：

```bash
# 1. 记录当前版本号并执行 SQLite WAL 一致性在线备份
git rev-parse --short HEAD
docker compose exec gpu-boats python3 -c \
  "import sqlite3; s=sqlite3.connect('/data/gpu_boats.db'); d=sqlite3.connect('/data/pre-upgrade.db'); s.backup(d); d.close(); s.close()"

# 2. 拉取最新代码并重建启动
git pull --ff-only origin main
docker compose up -d --build
docker compose ps
```

如需回滚，先执行 `docker compose stop gpu-boats`，切回升级前记录的提交或 Tag，如有数据库迁移则用 `/data/pre-upgrade.db` 恢复 `/data/gpu_boats.db`，再执行 `docker compose up -d --build` 即可。

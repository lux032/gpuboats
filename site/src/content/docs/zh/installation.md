---
title: "01. 安装部署与首次安全初始化"
description: "Docker Compose + Caddy 抗量子 TLS 1.3 生产部署与 Zero-Docker uv 本机快速启动指南。"
lang: "zh"
slugKey: "installation"
chapter: "01"
updated: "2026-12-15"
---

# 01. 安装部署与首次安全初始化

本指南介绍如何通过 **Docker Compose + Caddy（生产推荐）** 或 **Zero-Docker `uv`（本机快速体验）** 部署 GPU.Boats，并完成首次管理员初始化。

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

![首次安全初始化向导（含 ALTCHA PoW 验证）](/screenshots/01-setup-wizard.png)

### 3. 日常账号密码登录

初始化完成后，管理员与团队成员均通过标准登录页进入工作台。登录页同样受到自托管 ALTCHA PoW、IP + 账号双维度防爆破限流与 CSRF Origin 校验保护：

![账号密码登录页与 ALTCHA 人机校验](/screenshots/01-login-altcha.png)

> **TIP**
> 
> 勾选 **「记住此设备」** 默认保持登录 7 天（可通过 `.env` 中 `GPU_BOATS_SESSION_TTL_HOURS` 调整）。如需随时强制踢出所有设备，可在右上角用户菜单或 [06 团队与安全](/zh/docs/team-security/) 中一键 **「全部设备下线」**。

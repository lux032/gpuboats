---
title: "05. 接入外部项目、AI 助手（MCP）与 CLI"
description: "签发最小权限 Scoped API Key、配置 FastMCP 4、Webhook HMAC-SHA256 验签与 CLI 速查。"
lang: "zh"
slugKey: "integrations-mcp"
chapter: "05"
updated: "2026-12-16"
---

# 05. 接入外部项目、AI 助手（MCP）与 CLI

GPU.Boats 将“网页控制台登录态（Cookie + CSRF + ALTCHA）”与“程序化调用凭据（Scoped Bearer API Key）”严格隔离。管理员可以在左侧 **「接入集成」** 页面按三步为外部网站、AI 编程助手或异步回调系统生成最小权限凭据与可直接粘贴的配置代码。

![接入集成：三步场景化引导页](/screenshots/zh/05-integrations-wizard.png)

---

## 一、最小权限 Scoped API Key 体系

点击 **「接入集成 → 密钥管理」** 或使用引导页第 2 步签发专用 API Key。明文密钥仅在签发弹窗中展示一次，后台只存哈希摘要，支持随时一键吊销：

| 作用域 (`scope`) | 允许的操作 | 典型使用场景 |
| :--- | :--- | :--- |
| `endpoints:invoke` | 调用已发布模型端点的 `/embeddings`、`/rerank`、`/chat/completions`，以及手动预热（`POST /api/v1/endpoints/{id}/wake`）；**不含列表查询**（`GET /api/v1/endpoints` / `gpu-boats endpoints list` 需 `jobs:read`） | 外部网站、RAG 服务、Dify、独立站后端 |
| `jobs:read` | 只读总入口：查看任务状态、脱敏日志、下载输出产物，以及列表查询账号、平台能力、模板、体检器、运行实例与模型端点列表 | 只读监控看板、外部状态查询、`gpu-boats endpoints list` |
| `jobs:write` | 提交原始自定义 Python 脚本或取消工作区任务（**安全边界说明**：原始任务与模板任务的 `env_vars` 均使用 AES-256-GCM 独立加密存入 Vault，并在任务结束/取消后销毁，不在 SQLite 落盘明文；但远端执行脚本本身仍会读取这些环境变量，且原始脚本正文会持久化存储在 SQLite 中，请勿在脚本正文内硬编码密钥；旧版本库升级后建议执行 SQLite `VACUUM` 并轮换历史暴露密钥；仅拥有 `jobs:write` 而无 `jobs:read` 的密钥在取消任务时仅返回最小三字段 `{id, status, runtime_cleanup_state}`） | 受信任 CI/CD 流水线 |
| `templates:run` | 上传声明数据文件并按预设模板运行任务（不能提交自定义脚本，也不能越权取消他人任务） | 批处理数据管道、MCP 自动化调度 |
| `endpoints:manage` | 创建/删除/手动唤醒/手动休眠模型端点 | 运维脚本 |
| `webhooks:manage` | 创建/测试/删除 Webhook 订阅 | 自动化通知编排 |
| `admin` | 管理算力平台、团队成员、API Key 与任意运行实例（高危，切勿下发给业务应用） | 仅限管理员运维与受控部署脚本 |

> **CAUTION**
> 
> 严禁将包含 `admin` 作用域的密钥硬编码到前端代码、公开仓库或低信任外部应用中。遵循最小权限原则：外部推理接入默认仅需勾选 **`endpoints:invoke`**；AI 助手（MCP）默认建议仅勾选 **`endpoints:invoke` + `jobs:read` + `templates:run`**，按需再显式开启 `jobs:write` 或 `endpoints:manage`。

---

## 二、接入 AI 编程助手（FastMCP 4 `stdio`）

GPU.Boats 内置无状态 **FastMCP 4** 转发服务（`gpu-boats mcp serve`）。它不启动本地调度器，也不持有本地数据库锁，而是将所有工具调用通过 HTTPS REST API 安全转发给远端控制平面。全部工具严格原子非阻塞（例如 `submit_job` 立刻返回 `job_id`，绝不阻塞 AI 对话等待长时间 GPU 运算）。

在 **「接入集成 → 快速接入向导 → AI 编程助手接入 (MCP)」** 中，向导会自动生成可直接粘贴的 `mcpServers` JSON 配置：

![FastMCP 4 标准 mcpServers JSON 配置生成器](/screenshots/zh/05-mcp-and-keys.png)

### 1. 在客户端安装 CLI（含 `mcp serve`）

```bash
# 在需要运行 AI 编程助手的本机安装 gpu-boats（或 uv tool install）
uv tool install --python 3.15.3 git+https://github.com/web-casa/gpuboats.git
```

### 2. 配置 Antigravity / Claude Code / Codex / OpenCode

将以下 JSON 加入你的 AI 编程工具的 MCP 配置文件：

```json
{
  "mcpServers": {
    "gpu-boats": {
      "command": "gpu-boats",
      "args": ["mcp", "serve"],
      "env": {
        "GPU_BOATS_URL": "https://gpu.example.com",
        "GPU_BOATS_API_KEY": "<YOUR_SCOPED_API_KEY>"
      }
    }
  }
}
```

### 已注册的 FastMCP 4 工具清单（共 15 个）

- **发现与体检**：`list_providers`、`estimate_model_fit`、`list_accounts`、`sync_account_usage`、`list_templates`
- **批处理调度与监控**：`run_template`、`submit_job`、`list_jobs`、`get_job_status`、`get_job_logs`、`cancel_job`、`list_job_checkpoints`、`list_job_artifacts`
- **运行实例治理**：`list_runtimes`、`stop_runtime`

> **NOTE**
> 
> Scale-to-Zero 按需模型推理（`/embeddings`、`/rerank`、`/chat/completions`）与端点启停请直接使用标准 OpenAI/Cohere REST API、仓库内置 Python/TypeScript SDK 或 `gpu-boats endpoints list|wake|sleep` 命令。

### 3. 如果你的控制平面使用企业内网/自签 CA 证书

GPU.Boats 严禁通过 `verify=False` 降级 TLS 校验。若控制平面使用企业私有 CA，请在客户端或 `mcpServers.env` 中配置受信任 CA 证书路径：

```json
"env": {
  "GPU_BOATS_URL": "https://gpu.example.com",
  "GPU_BOATS_API_KEY": "<YOUR_SCOPED_API_KEY>",
  "SSL_CERT_FILE": "/path/to/your-company-ca.crt"
}
```

- **Python / `gpu-boats` CLI / FastMCP**：读取 `SSL_CERT_FILE`。
- **Node.js / TypeScript SDK（`gpuBoatsClient.ts`）**：设置 `NODE_EXTRA_CA_CERTS=/path/to/your-company-ca.crt`。

---

## 三、Webhook 异步回调、HMAC 验签与 SSRF 防护

对于耗时数分钟的批量向量化、多语言翻译或语音转写任务，可在 **「接入集成 → Webhook」** 中配置回调地址，任务结束瞬间即可收到 JSON 推送：

![Webhook 异步回调配置与 HMAC-SHA256 验签说明](/screenshots/zh/05-webhooks.png)

### 支持的订阅事件

- `job.succeeded`（任务成功）
- `job.failed`（任务失败）
- `job.cancelled`（任务取消）
- `endpoint.state_changed`（按需端点状态变化，覆盖 `warming` / `warm` / `draining` / `stopping` / `sleeping` / `error`）

> **NOTE**
> 
> Webhook 采用内存有界队列（最大积压 256 条，固定 4 个异步工作协程 + 独立 DNS 线程池）做尽力投递（Best-Effort Delivery，单条最多重试 3 次），不会拖垮控制平面；队列饱和或进程异常重启期间可能丢弃待发通知，强一致审计请以控制平面 REST API/SQLite 为最终事实源。

### 接收端 HMAC-SHA256 验签示例（内置 SDK / 原生 Python）

每次推送都会携带 `X-GpuBoats-Timestamp`（Unix 秒级时间戳）与 `X-GpuBoats-Signature`（格式 `sha256=<hex>`，签名原文为 `f"{timestamp}.".encode() + raw_body`）。请使用创建 Webhook 时返回的 `signing_secret` 校验 5 分钟时间戳窗口与签名，并按响应体中的 `event_id` 执行幂等去重。

可直接调用仓库单文件客户端内置的静态验签方法（Python `GpuBoatsClient.verify_webhook_signature` / TypeScript `GpuBoatsClient.verifyWebhookSignature`）：

```python
from gpu_boats_client import GpuBoatsClient

ok = GpuBoatsClient.verify_webhook_signature(
    secret="whsec_...",
    timestamp_header=request.headers.get("X-GpuBoats-Timestamp"),
    signature_header=request.headers.get("X-GpuBoats-Signature"),
    raw_body=await request.body(),
)
```

或使用 Python 标准库自行实现：

```python
import hashlib
import hmac
import time


def verify_gpuboats_webhook(
    raw_body: bytes,
    timestamp_header: str,
    signature_header: str,
    secret: str,
) -> bool:
    try:
        timestamp = int(timestamp_header)
    except (TypeError, ValueError):
        return False

    # 拒绝超过 5 分钟的时间戳以防重放攻击
    if abs(int(time.time()) - timestamp) > 300:
        return False

    message = f"{timestamp}.".encode() + raw_body
    expected = "sha256=" + hmac.new(
        secret.encode("utf-8"), message, hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(expected.encode(), signature_header.strip().encode())
```

### 内置 SSRF 安全策略

- **默认严格公网 HTTPS**：拒绝 `http://`、回环地址（`127.0.0.0/8`、`::1`）、内网地址（`10.0.0.0/8`、`172.16.0.0/12`、`192.168.0.0/16`）、CGNAT（`100.64.0.0/10`）以及 IPv4 映射 IPv6 地址（`::ffff:127.0.0.1`），投递前在有界超时内异步重解析 DNS 固定目标 IP、采用流式读取响应头且**禁止跟随 301/302 重定向**（触发 `redirect_blocked`）。
- **云厂商元数据永久封禁**：即使为了内网联调在 `.env` 中开启了 `GPU_BOATS_ALLOW_PRIVATE_WEBHOOKS=true`，IPv4 链路本地（`169.254.0.0/16`）、IPv6 链路本地（`fe80::/10`）、阿里云元数据（`100.100.100.200`）以及 **AWS IPv6 IMDS（`fd00:ec2::254`）** 仍会被永久拦截返回 `400`。

---

## 四、`gpu-boats` / `gpuboats` CLI 速查与退出码

安装后同时提供 `gpu-boats` 与短别名 `gpuboats`：

```bash
export GPU_BOATS_URL="https://gpu.example.com"
export GPU_BOATS_API_KEY="gb_你的密钥"

gpu-boats doctor                                       # 本地环境与依赖自检
gpu-boats up --provider-mode mock                      # Zero-Docker 一键本地启动
gpu-boats providers                                    # 查看 7 大算力平台能力矩阵
gpu-boats estimate --model Qwen/Qwen3.8-27B --quant awq-4bit --minutes 15  # 显存与 15 分钟 CU 体检
gpu-boats accounts list                                # 查看已接入算力平台与余额
gpu-boats accounts auth colab-pro-1                    # 交互完成 Google Colab OAuth2 隔离授权
gpu-boats accounts unfreeze <account_id>               # 人工核实释放后解冻异常账号
gpu-boats templates list                               # 查看全部 15 套声明式模板
gpu-boats templates run gpu-smoke-test --account colab-pro-1 --gpu T4 --max-cu 1.0
gpu-boats jobs list --limit 20                         # 查看任务列表
gpu-boats jobs status <job_id>                         # 查看单任务详情
gpu-boats jobs logs <job_id>                           # 拉取脱敏日志
gpu-boats jobs cancel <job_id>                         # 取消运行中任务
gpu-boats runtimes list --active-only                  # 查看活跃远端实例
gpu-boats endpoints list                               # 查看按需模型端点状态
gpu-boats endpoints wake <endpoint_id>                 # 手动预热休眠端点
gpu-boats endpoints sleep <endpoint_id>                # 手动休眠释放回 0 CU
gpu-boats auth create-admin --offline --username admin --data-dir /data     # 离线创建管理员
gpu-boats auth reset-password --offline --username admin --data-dir /data   # 离线重置密码
gpu-boats mcp serve                                    # 启动无状态 FastMCP 4 stdio 服务
```

### CLI 标准退出码约定

- **`0`**：执行成功。
- **`1`**：远端 API 返回业务或认证错误（4xx / 5xx）或网络失败。
- **`2`**：本地命令行参数解析错误或缺少必填参数。

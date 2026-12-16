---
title: "07. API 与 SDK 速查"
description: "单文件零依赖 Python / TypeScript 客户端用法、Scale-to-Zero 核心接口契约、HTTP 状态码与 503 唤醒重试规范。"
lang: "zh"
slugKey: "api-sdk"
chapter: "07"
updated: "2026-12-16"
---

# 07. API 与 SDK 速查

GPU.Boats 提供统一的 REST 控制平面 API 以及两份**单文件、零额外第三方依赖**的官方客户端（位于仓库 `examples/integrations/`），可直接复制到任意 Python、Node.js、Bun、Deno 或 Cloudflare Workers 项目中使用。

---

## 认证方式

外部业务系统与 AI Agent 通过 **Scoped API Key**（`Authorization: Bearer <key>`）调用 API；Web 控制台则使用 `HttpOnly + SameSite=Strict` 会话 Cookie 配合 `X-CSRF-Token` 与 `Origin` 校验。

| 作用域（Scope） | 适用范围 |
| :--- | :--- |
| `endpoints:invoke` | 调用已发布的 Embedding / Rerank / Chat 按需模型端点及手动预热（`POST /api/v1/endpoints/{id}/wake`）；**不含端点列表查询**（`GET /api/v1/endpoints` 需 `jobs:read`） |
| `endpoints:manage` | 创建、手动唤醒/休眠、删除按需模型端点 |
| `jobs:read` | 只读总入口：查看作业状态、脱敏日志（含 SSE 流式日志）、下载产物，以及查询账号、平台能力、模板、体检器、运行实例与端点列表 |
| `jobs:write` | 提交自定义脚本作业、取消作业、停止本人关联运行时 |
| `templates:run` | 上传暂存输入文件、调用显存体检（`POST /api/v1/estimator/check`）并通过 14 套内置模板提交任务 |
| `webhooks:manage` | 管理 Webhook 订阅与发送测试投递 |
| `admin` | 全部管理权限（算力平台接入、解冻账号、团队成员管理、API Key 与确认未知停机） |

---

## 核心端点 API 契约

### 1. OpenAI 兼容向量化

```http
POST /api/v1/endpoints/{endpoint_id}/embeddings
Authorization: Bearer <YOUR_SCOPED_API_KEY>
Content-Type: application/json
```

```json
{
  "input": ["Linux epoll event loop optimization", "Scale-to-Zero GPU inference"],
  "normalize": true,
  "wait": true
}
```

### 2. Cohere 兼容检索重排

```http
POST /api/v1/endpoints/{endpoint_id}/rerank
Authorization: Bearer <YOUR_SCOPED_API_KEY>
Content-Type: application/json
```

```json
{
  "query": "Linux epoll tuning",
  "documents": ["Cooking pasta recipe", "Linux kernel epoll tuning guide"],
  "top_n": 1,
  "return_documents": true,
  "wait": true
}
```

### 3. OpenAI 兼容对话补全

```http
POST /api/v1/endpoints/{endpoint_id}/chat/completions
Authorization: Bearer <YOUR_SCOPED_API_KEY>
Content-Type: application/json
```

```json
{
  "messages": [
    { "role": "system", "content": "You are a concise technical assistant." },
    { "role": "user", "content": "Explain why Scale-to-Zero saves GPU quota." }
  ],
  "max_tokens": 512,
  "temperature": 0.3,
  "wait": true
}
```

---

## HTTP 503 唤醒与错误处理契约

当端点处于休眠或冷启动阶段，控制平面会返回结构化 JSON 错误并附带 `Retry-After` 响应头：

| HTTP 状态码 | `error_code` | 含义与推荐处理 |
| :---: | :--- | :--- |
| `503` | `ENDPOINT_WARMING` | 远端 GPU 正在拉起或加载模型权重，按 `Retry-After` 退避重试 |
| `503` | `ENDPOINT_DRAINING` | 端点正在排空休眠，稍后重试可触发新一轮唤醒 |
| `503` | `ENDPOINT_NOT_READY` | 端点状态并发切换中，短暂退避后重试 |
| `503` | `ENDPOINT_CAPACITY_EXCEEDED` / `GLOBAL_ENDPOINT_CAPACITY_EXCEEDED` | 达到每账号或全局活跃端点上限，需等待其他端点休眠或手动休眠 |
| `503` | `GPU_KILL_SWITCH_ACTIVE` | 已启用全局熔断开关 `GPU_BOATS_GPU_KILL_SWITCH=true`，暂停一切新 GPU 分配与唤醒 |
| `422` | `BUDGET_EXCEEDED` / `MONTHLY_BUDGET_EXCEEDED` | 触发每日或 30 天滚动 CU 硬上限，系统已自动休眠释放显卡 |
| `502` | `ENDPOINT_INVALID_RESPONSE` | 远端推理 worker 返回畸形响应；连续 3 次异常将触发健康熔断并排空 GPU |
| `409` | `ENDPOINT_BUSY` | 端点正处于冷启动锁竞争中，稍后重试管理操作 |

---

## Python SDK（零第三方依赖）

文件位置：`examples/integrations/python/gpu_boats_client.py`

```python
from gpu_boats_client import GpuBoatsClient

with GpuBoatsClient(
    "https://gpu.example.com",
    "gb_scoped_key",
    timeout=180.0,
    max_retry_seconds=180.0,
    max_response_bytes=32 * 1024 * 1024,
) as client:
    vectors = client.embeddings("ep-embeddinggemma-2", ["hello world"])
    reranked = client.rerank(
        "ep-jina-reranker",
        query="kernel tuning",
        documents=["pasta recipe", "linux kernel sysctl guide"],
        top_n=1,
    )
    answer = client.chat(
        "ep-lfm3-1-7b",
        [{"role": "user", "content": "Summarize GPU.Boats in one sentence."}],
    )

# 内置 HMAC-SHA256 Webhook 验签（含 5 分钟防重放窗口）
is_valid = GpuBoatsClient.verify_webhook_signature(
    secret="whsec_...",
    timestamp_header=request.headers.get("X-GpuBoats-Timestamp"),
    signature_header=request.headers.get("X-GpuBoats-Signature"),
    raw_body=raw_body_bytes,
)
```

> **NOTE**
>
> **内建安全与稳定性保证**：
> - **严格禁止 3xx 重定向**：默认挂载 `_NoRedirectHandler`，即使传入自定义 `urllib.request.OpenerDirector`（如企业代理或私有 CA）也会自动剥离重定向处理器，杜绝 `Authorization: Bearer` 泄露。
> - **单调墙钟截止时间**：逐块读取并动态收紧底层 socket 超时，即使服务端慢速滴灌也不会突破 `max_retry_seconds` 或 `timeout`。
> - **32 MiB 响应体上限**：支持 `Content-Length` 预检与流式累加双重拦截，并即时关闭 503 响应 socket。

---

## TypeScript SDK（Node 20+ / Bun / Deno / Workers）

文件位置：`examples/integrations/typescript/gpuBoatsClient.ts`

```ts
import { GpuBoatsClient } from './gpuBoatsClient';

const client = new GpuBoatsClient('https://gpu.example.com', process.env.GPU_BOATS_KEY!, {
  maxRetryMs: 180_000,
  timeoutMs: 180_000,
  maxResponseBytes: 32 * 1024 * 1024,
});

const vectors = await client.embeddings('ep-embeddinggemma-2', ['Scale-to-Zero embeddings']);
const ranked = await client.rerank('ep-jina-reranker', 'epoll tuning', [
  'pasta recipe',
  'Linux epoll guide',
]);
const reply = await client.chat('ep-lfm3-1-7b', [
  { role: 'user', content: 'List three benefits of self-hosted GPU orchestration.' },
]);

// 内置 Web Crypto HMAC-SHA256 Webhook 验签
const ok = await GpuBoatsClient.verifyWebhookSignature(
  process.env.GPU_BOATS_WEBHOOK_SECRET!,
  req.headers.get('x-gpuboats-timestamp'),
  req.headers.get('x-gpuboats-signature'),
  new Uint8Array(await req.arrayBuffer())
);
```

---

## 管理员应急接口（Escape Hatch）

若远端云平台发生网络失联导致运行时或端点长期停留在 `unknown` / `error` 状态，管理员在云厂商后台人工确认实例已销毁后，可调用以下两个受审计的逃生通道接口恢复账号与端点可用性：

- `POST /api/v1/runtimes/{runtime_id}/acknowledge-stopped?note=...`（需 `admin`）
- `POST /api/v1/endpoints/{endpoint_id}/acknowledge-stopped?note=...`（需 `admin`）
- `POST /api/v1/accounts/{account_id}/unfreeze`（需 `admin`）

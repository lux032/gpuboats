---
title: "04. Scale-to-Zero 按需模型端点"
description: "一句话部署 OpenAI / Cohere 兼容 Chat、Embedding 与 Rerank 端点，闲置归零、请求自动唤醒。"
lang: "zh"
slugKey: "model-endpoints"
chapter: "04"
updated: "2026-12-16"
---

# 04. Scale-to-Zero 按需模型端点

Google Colab 与许多按量 GPU 平台都不允许（或不划算）24 小时常驻跑模型。**Scale-to-Zero 按需模型端点** 就是为此设计的“曲线在线推理”方案：

- **平时休眠 `0 CU`**：没有业务流量时，端点处于 `sleeping` 休眠态，不占用任何远端 GPU。
- **流量到达自动唤醒**：当外部项目（如你的 RAG 知识库、独立站后端或 Dify）向端点发送请求时，控制平面自动拉起远端 GPU、启动本地环回推理 Worker，并在热态下持续低延迟复用。
- **闲置超时或触达日预算自动归零**：超过设定的闲置时间（如 5 分钟无调用）、超过单次会话最长上限，或当日累计消耗达到 `max_daily_cu` 硬上限时，后台调度器会自动排空在途请求并彻底释放远端显卡回 `0 CU`。

---

## 一句话创建按需模型端点

在左侧菜单进入 **「模型端点 → 一句话新建端点」**，页面以自然语言填空形式呈现（支持 35 款精选端点模型，涵盖语义向量 Embedding、搜索精排 Rerank 与对话/翻译 LLM）：

![用一句话配置 Scale-to-Zero 按需模型端点](/screenshots/zh/04-endpoints-wizard.png)

点击句子中任意高亮词即可调整：

1. **模型名称**：支持 Embedding（如 `EmbeddingGemma 2`）、Rerank（如 `Jina Reranker v3.5`）、通用/代码 LLM（如 `Qwen3.8-27B`、`SenseNova-Loop-9B`、`LFM3-1.7B`）以及分层 MoE 模型（如 `Qwen4-35B-A3B`）。
2. **协议类型**：
   - `语义向量 API` → OpenAI 兼容 `POST /api/v1/endpoints/{id}/embeddings`
   - `搜索精排 API` → Cohere 兼容 `POST /api/v1/endpoints/{id}/rerank`
   - `对话与翻译 API` → OpenAI 兼容 `POST /api/v1/endpoints/{id}/chat/completions`
3. **接口路径（Slug）**：自定义语义化端点 ID（如 `rag-embedding-v1`、`qwen38-chat`）。
4. **自动休眠时间（`idle_ttl_seconds`）**：支持 1 分钟至 15 分钟（60–900 秒）。
5. **每日 CU 硬上限（`max_daily_cu`）**：按 UTC 自然日独立核算（跨 UTC 00:00 零点自动切分计费，不将前一日运行时长计入新一天）。

点击右下角 **「创建并进入在线试跑 →」** 后，端点以 **`0 CU` 休眠态** 创建完成，不会立刻扣费。

---

## 原地在线试跑与标准 SDK 接入代码

切换到 **「我的端点」** 并点击任意端点的 **「试跑 & 代码」**，即可在一屏内完成热态调试与代码复制：

![已就绪按需模型端点：原地在线试跑返回 JSON 与 OpenAI Python 接入代码](/screenshots/zh/04-endpoints-active-code.png)

- **顶部状态栏**：实时显示端点状态（`热态就绪` / `唤醒中` / `休眠中 (0 CU)`）、卡型、量化精度、自动休眠阈值与当日已用 CU（如 `0.26/5.0 CU`），并支持一键 **「立即休眠 (0 CU)」** 或 **「手动预热」**。
- **左侧「原地在线试跑」**：输入测试文本或 Prompt，点击 **「发一条测试请求」**，实时查看 `HTTP 200` 标准 JSON 返回结果。
- **右侧「外部项目接入代码」**：一键切换 `Python` / `cURL` / `TypeScript` 代码模板，直接兼容官方 `openai` SDK（提示：请在 [第 05 章](/zh/docs/integrations-mcp/) 签发仅含 `endpoints:invoke` 作用域的受限密钥，切勿在业务代码中使用管理员密钥）。

---

## 外部项目调用示例

### 1. Python（标准 OpenAI SDK — Embedding / Chat）

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://gpu.example.com/api/v1/endpoints/rag-embedding-v1",
    api_key="gb_live_YOUR_SCOPED_KEY",  # 仅需 endpoints:invoke 作用域
)

# 首次调用若处于休眠态，可传入 extra_body={"wait": True} 同步等待冷启动完成
res = client.embeddings.create(
    model="google/embeddinggemma-2",
    input=["GPU.Boats 按需唤醒模型端点，空闲自动归零。"],
    extra_body={"wait": True},
)
print("向量维度:", len(res.data[0].embedding))
```

### 2. 使用仓库内置弹性客户端（支持 `503 ENDPOINT_WARMING` 自动重试）

仓库在 `examples/integrations/python/gpu_boats_client.py` 与 `examples/integrations/typescript/gpuBoatsClient.ts` 提供了专门针对冷启动优化的轻量客户端，当端点返回 `503 ENDPOINT_WARMING`、`503 ENDPOINT_DRAINING` 或 `503 ENDPOINT_NOT_READY` 时，会按有界最大重试时长（默认 180 秒）与 `Retry-After` 头（缺省默认退避 5 秒）自动等待就绪，并禁用 3xx 重定向以防 Bearer Token 泄露：

```python
from examples.integrations.python.gpu_boats_client import GpuBoatsClient

with GpuBoatsClient(
    base_url="https://gpu.example.com",
    api_key="gb_live_YOUR_SCOPED_KEY",
) as gb:
    vectors = gb.embeddings("rag-embedding-v1", ["你好，世界"])
    ranked = gb.rerank("rag-rerank-v1", query="Linux epoll", documents=["doc A", "doc B"])
    reply = gb.chat("qwen38-chat", [{"role": "user", "content": "解释一下 Scale-to-Zero"}])
```

---

## 并发容量限制、计费规则与紧急熔断开关

在生产环境使用按需端点时，请务必了解以下 4 项内置保护机制：

1. **单账号与全局同时热态端点上限（默认 `1` / `2`）**：
   - 默认环境变量 `GPU_BOATS_MAX_WARM_ENDPOINTS_PER_ACCOUNT=1`、`GPU_BOATS_MAX_TOTAL_WARM_ENDPOINTS=2`（可在 `.env` 中按你的平台并发配额调整）。
   - 容量计数覆盖所有尚未确认释放资源的端点（含 `warming`、`warm`、`draining`、`stopping` 及仍持有远端 Runtime 的 `error` 状态）。如果同账号下已有 1 个端点占用槽位，唤醒第二个端点会返回 **`503 ENDPOINT_CAPACITY_EXCEEDED`**；若超过全局热态上限，则返回 **`503 GLOBAL_ENDPOINT_CAPACITY_EXCEEDED`**。
2. **完整的每日 & 账号级滚动月度 CU 预算护栏 + 最大会话排空**：
   - 唤醒前原子预留：同时检查端点当日上限 `max_daily_cu` 与所属账号 30 天滚动月度上限 `max_monthly_cu`（统一汇总批处理与端点消耗），并在进入 `warming` 的同一事务内预留冷启动最低 2 分钟 CU（防止并发批任务与冷启动重复消耗同一余额）；超限时分别返回 `422 BUDGET_EXCEEDED` 或 `422 MONTHLY_BUDGET_EXCEEDED`，不会分配远端 GPU。
   - 墙钟计费与跨日完整记账：冷启动成功按 `max(2 分钟最低启动成本, 实际启动墙钟)` 结算（跨 UTC 午夜时当日上限按午夜后重置，账号 30 天月度账本保留完整墙钟区间）；热态期间严格按墙钟时长累加 CU（不对高频请求虚增最低费，也不把未执行请求写入账本）。到达 `max_session_seconds`、端点日上限或账号月度上限时，端点立即切换为 **`draining`** 拒绝新请求（返回 `503 ENDPOINT_DRAINING`），等待已有在途推理完成（或到达硬排空截止时间强制中止）后自动释放回 `0 CU`。
3. **控制平面重启自愈、健康熔断与异常核销**：
   - 远端推理 Worker 使用受 `0600` 权限保护的随机 Token 认证（不硬编码进调用脚本）；如果控制平面容器发生重启导致内存 Token 丢失，下次唤醒或调用会自动以 Fail-Closed 方式先确认停止旧远端实例、再拉起全新实例，绝不重复计费。
   - **健康熔断**：热态端点连续 3 次远端推理 Worker 异常（`ENDPOINT_UPLOAD_FAILED` / `ENDPOINT_INVOKE_FAILED` / `ENDPOINT_RESPONSE_MISSING`）后，系统自动切换至 `draining` 并触发休眠释放，防止崩溃后的无响应实例持续空转消耗 CU。
   - **管理员核销逃生出口**：若唤醒期间因网络中断或停机导致端点停留在 `error`/`stopping` 且账号冻结，管理员在云厂商控制台确认远端无残留实例后，可调用 `POST /api/v1/endpoints/{id}/acknowledge-stopped`（二次远端核验通过后留痕归零回 `sleeping`），随后执行 `gpu-boats accounts unfreeze <account_id>` 解冻。
4. **全局紧急熔断开关（`GPU_BOATS_GPU_KILL_SWITCH`）**：
   - 如遇异常流量需要瞬间禁止一切新 GPU 分配与端点唤醒，请在 `.env` 中设置：
     ```ini
     GPU_BOATS_GPU_KILL_SWITCH=true
     ```
   - **注意**：该开关为**启动期配置**，修改 `.env` 后必须重启服务（`docker compose up -d --force-recreate gpu-boats`）才会生效；生效后所有新 GPU 任务与端点唤醒将立即返回 **`503 GPU_KILL_SWITCH_ACTIVE`**，后台调度器同时暂停领取已排队的历史 GPU 任务（保留 CPU 任务、日志查看与手动休眠释放）。

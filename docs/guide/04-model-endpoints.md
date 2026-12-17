# 04. 模型端点：Colab 常驻 API 与 Scale-to-Zero 按需推理

GPU.Boats 支持将任意兼容的 Hugging Face 开源模型部署为标准 OpenAI / Cohere API 端点，并提供两种生命周期模式：

- **常驻 API 模式（`always_on`，面向 Google Colab 优化）**：
  - 专为轻量翻译 API（如沉浸式翻译、Bob、Pot）、个人助手或持续高频检索设计。
  - **免 15 分钟空闲回收与 1–2 小时会话硬驱逐**：只要 `keep_warm_active=true` 且未达日预算上限，端点持续热态在线。
  - **周期性 `/healthz` 保活与 12 小时 Colab 回收自愈**：后台调度器按默认 8 分钟（480s）间隔通过轻量 `/healthz` 探针维持 Colab 会话活跃；当 Google Colab 到达约 12 小时平台上限主动回收 VM 时，控制平面安全核验旧实例已消失（不误触发账号冻结）并按有界退避（`60s → 180s → 600s`，最多 3 次）自动重新拉起。
  - **控制平面重启无感接管**：常驻端点的 Worker 鉴权 Token 以 AES-256-GCM 密文存入 `CredentialVault`；控制平面重启后先探测 `/healthz`，确认远端仍健康后直接无缝接管，不重复销毁重建。
  - **硬预算止损不跨天偷跑**：达到 `max_daily_cu` 或触发紧急熔断开关时，端点立即排空并暂停（`keep_warm_active=false`, `pause_reason="daily_budget"` / `"kill_switch"`），**不会**在 UTC 零点自动复启，必须由管理员调高预算或手动唤醒恢复。
- **按需自动休眠模式（`scale_to_zero`，默认）**：
  - **平时休眠 `0 CU`**：无流量时完全释放远端 GPU。
  - **流量到达自动唤醒**：外部应用调用时自动拉起远端 GPU 并启动环回推理 Worker。
  - **闲置超时自动归零**：支持 1 分钟至 120 分钟（`60–7200` 秒）闲置自动休眠。

---

## 自定义 Hugging Face 模型 + 实时 T4 显存/量化预检

在左侧菜单进入 **「模型端点 → 一句话新建端点」**，页面以 **自定义 Hugging Face 模型 ID 输入框** 为首选入口，并附带 **7 款经实时 Hugging Face 配置与 Colab T4（15 GiB 可用显存）核验的精选模型**：

| 场景 | 模型 ID | 推荐显卡 & 量化 | 默认上下文 |
| :--- | :--- | :--- | :--- |
| 轻量极速翻译 | `tencent/Hy-MT3-1.8B` | T4 · `fp16` | `4096` |
| 通用 7B 对话/翻译 | `Qwen/Qwen2.5-7B-Instruct-AWQ` | T4 · `awq` | `4096` |
| 轻量对话/翻译 | `Qwen/Qwen2.5-3B-Instruct` | T4 · `fp16` | `4096` |
| Qwen3 轻量推理 | `Qwen/Qwen3-4B-Instruct-2507` | T4 · `fp16` | `4096` |
| 多语种语义向量 | `BAAI/bge-m3` | T4 · `fp16` | — |
| 轻量多语向量 | `Qwen/Qwen3-Embedding-0.6B` | T4 · `fp16` | — |
| 跨语种搜索精排 | `BAAI/bge-reranker-v2-m3` | T4 · `fp16` | — |

输入任意公开 Hugging Face `org/repo` 后，前端自动调用 `POST /api/v1/endpoints/preflight` 实时拉取 `config.json` 与 safetensors 元数据，在真正分配 Colab GPU 之前拦截以下必然失败的配置：

1. **T4 架构不兼容量化**：拦截 `fp8`、`bf16`、`mxfp4` 等 Turing `sm_75` 不支持的精度（强制引导使用 `fp16` / `awq` / `gptq`）。
2. **伪量化检测**：用户选择 `awq` / `gptq` 但远端仓库并无对应 `quantization_config` 权重时直接拒绝（避免 vLLM 启动崩溃）。
3. **自定义远程代码与受限仓库**：检测 `auto_map`（需要 `trust_remote_code`）或 Gated 私有仓库并给出明确阻断提示。
4. **显存预算与上下文保护**：按 Colab T4 `15.0 GiB` 可用显存与 `0.88` vLLM 显存利用率精确计算权重 + KV Cache 占用，自动给出安全的 `recommended_max_model_len`（如 `4096`）防止 32k/128k 默认上下文直接 OOM。

---

## OpenAI 翻译插件与外部项目接入

LLM 端点底层使用 **环回 `vllm serve`（`127.0.0.1` + `--dtype half --enforce-eager --gpu-memory-utilization 0.88`）**，原生支持模型 Chat Template 与线程安全并发，并完整兼容 **沉浸式翻译、Bob、Pot、OpenAI SDK** 等客户端：

- **OpenAI Base URL**：`https://<你的域名>/api/v1/endpoints/<endpoint_id>`
- **模型探测端点**：`GET /api/v1/endpoints/<endpoint_id>/models`（供翻译插件测试连通性与拉取模型列表）
- **流式输出兼容**：`POST /api/v1/endpoints/<endpoint_id>/chat/completions` 支持 `stream: true`（返回标准 `text/event-stream` SSE 分片与 `data: [DONE]`）以及 `developer`/`tool` 角色、多段 `content` 数组、`max_completion_tokens`、`top_p`、`stop`、惩罚项与 `enable_thinking`（如 Qwen3 关闭思考模式提速翻译）。
- **浏览器扩展 CORS**：仅对 `/api/v1/endpoints/{id}/*` 开放无 Cookie 的 Bearer Token 跨域访问（`Access-Control-Allow-Origin: *`, `allow_credentials=False`），不影响管理面 Cookie 边界。

### Python（OpenAI SDK 流式翻译示例）

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://gpu.example.com/api/v1/endpoints/ep-hy-mt3-translate",
    api_key="gb_live_YOUR_SCOPED_KEY",  # 仅需 endpoints:invoke 作用域
)

stream = client.chat.completions.create(
    model="tencent/Hy-MT3-1.8B",
    messages=[
        {"role": "system", "content": "Translate into concise Simplified Chinese."},
        {"role": "user", "content": "Always-on Colab endpoints eliminate 15-minute idle evictions."},
    ],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

---

## 在线编辑端点配置与 CLI 管理

无需删除重建端点，可直接通过 Web 端 **「编辑」** 按钮、REST API `PATCH /api/v1/endpoints/{id}` 或 CLI 修改端点配置：

- **热修改字段（运行中即可生效）**：`lifecycle_mode`（`always_on` ↔ `scale_to_zero`）、`idle_ttl_seconds`（`60–7200`）、`max_daily_cu`（`0.5–500`）。若把 `max_daily_cu` 调低于当日已用量，控制平面立即触发排空休眠。
- **休眠态修改字段（需先休眠，否则返回 `409 ENDPOINT_MUST_BE_SLEEPING`）**：`model_name`、`quantization`、`accelerator`、`max_model_len`、`engine`、`capability`。

```bash
# 创建 Colab 常驻翻译端点
gpu-boats endpoints create \
  --id ep-translate \
  --account colab-main \
  --model tencent/Hy-MT3-1.8B \
  --capability llm \
  --accelerator T4 \
  --quantization fp16 \
  --lifecycle-mode always_on \
  --max-daily-cu 50

# 启动常驻并等待热态就绪
gpu-boats endpoints wake ep-translate

# 热调日预算上限或切换为按需休眠
gpu-boats endpoints update ep-translate --max-daily-cu 30 --lifecycle-mode scale_to_zero

# 暂停常驻释放 GPU（0 CU）
gpu-boats endpoints sleep ep-translate
```

---

## 并发容量限制、计费规则与紧急熔断开关

1. **单账号与全局同时热态端点上限（默认 `2` / `4`）**：
   - 默认环境变量 `GPU_BOATS_MAX_WARM_ENDPOINTS_PER_ACCOUNT=2`、`GPU_BOATS_MAX_TOTAL_WARM_ENDPOINTS=4`、`GPU_BOATS_ENDPOINT_KEEPALIVE_INTERVAL_SECONDS=480`。
   - 超限时分别返回 `503 ENDPOINT_CAPACITY_EXCEEDED` 或 `503 GLOBAL_ENDPOINT_CAPACITY_EXCEEDED`。
2. **每日 & 账号 30 天滚动月度 CU 预算护栏**：
   - Colab T4 约 `1.96 CU/h`（24h 常驻约 `47.0 CU/天`）。系统在唤醒前原子校验端点日上限 `max_daily_cu` 与账号月上限 `max_monthly_cu`，超限返回 `422 BUDGET_EXCEEDED` 或 `422 MONTHLY_BUDGET_EXCEEDED`。
   - 常驻端点触达日上限后自动排空释放并进入 `pause_reason="daily_budget"` 暂停态，不会在次日 UTC 零点自动复启。
3. **远端 4xx 错误隔离与健康熔断**：
   - 客户端请求格式问题（如超长上下文导致的远端 4xx 错误）返回对应 4xx 错误码，**不计入** `health_failures`，不会误杀健康的常驻 Worker。
   - 仅真正的远端 Worker 崩溃/失联（5xx/超时/上传失败）计入连续失败；连续 3 次失败后自动排空释放；若为 `always_on` 且 `keep_warm_active=true`，随后进入有界自愈重试。
4. **全局紧急熔断开关（`GPU_BOATS_GPU_KILL_SWITCH=true`）**：
   - 启用后立即阻断所有新 GPU 分配、端点唤醒与常驻自愈重试（返回 `503 GPU_KILL_SWITCH_ACTIVE`），并将所有活跃常驻端点暂停释放。

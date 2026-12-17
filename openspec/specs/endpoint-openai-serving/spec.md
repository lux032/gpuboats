# endpoint-openai-serving Specification

## Purpose

Hardens the remote Colab T4 model worker for safe concurrent serving and high-quality instruction/translation output, while making GPU.Boats endpoints drop-in compatible with real-world OpenAI SDKs and browser/desktop translation clients (such as Immersive Translate, Bob, and Pot).

## Requirements

### Requirement: Thread-safe remote serving with T4 memory guardrails and native chat templates
远端 Colab Worker SHALL 在 `vllm`、`llamacpp` 与 `SentenceTransformers` 多推理后端下安全处理并发请求，执行 GPU 显存护栏，且正确加载原生 tokenizer 与 chat template。

#### Scenario: LLM endpoints run via loopback `vllm serve` with T4 safety flags
- **WHEN** 解析为 `vllm` 的 `llm` 端点在 Colab T4 上启动
- **THEN** Worker 以仅回环（`127.0.0.1`）方式启动 `vllm serve` 并附带 `--dtype half`、`--enforce-eager`、`--gpu-memory-utilization 0.88`、`--max-model-len <配置或推荐值>` 且禁用 `--trust-remote-code`，完整保持既有 SafeTensors / AWQ / GPTQ 的服务能力不退化

#### Scenario: LLM endpoints with `llamacpp` run via loopback CUDA `llama-server`
- **WHEN** 解析为 `llamacpp` 的 `llm` 端点在 Colab CUDA 运行时（T4 SM 7.5 或更高架构 GPU）上启动
- **THEN** Worker 自动检测 GPU 计算能力与 CUDA 环境，优先使用缓存或固定版本的兼容 CUDA 预编译 `llama-server`（不兼容时自动降级为带心跳输出的 CUDA 源码编译），按固定 revision 下载/缓存/校验目标 GGUF 文件（含分片全集），并以仅回环（`127.0.0.1`）方式启动 `llama-server`，正确应用 GPU offload 层数（默认尽可能全层加载至 GPU）、上下文长度、并发槽位、Batch/uBatch Size、KV Cache 精度与原生 tokenizer/chat template（`--jinja`）

#### Scenario: `llamacpp` worker surfaces actionable diagnostics for OOM, unsupported architecture, or bad quant
- **WHEN** `llama-server` 因显存 OOM、不支持的模型架构、不兼容量化类型或 GGUF 下载损坏/不完整而启动失败
- **THEN** Worker 按进程组清理残留子进程，捕获脱敏 stderr 诊断日志，并返回分类明确、可执行的错误信息（OOM 时给出降低上下文、减少并发槽位或改用更低位量化等建议）

#### Scenario: Embedding and Rerank workers serialize GPU execution in FP16
- **WHEN** 并发请求命中 T4 上的 `embedding` 或 `rerank` 端点
- **THEN** 远端 Worker 以显式 `float16` 在 CUDA 加载模型，并用同步锁串行保护推理调用，避免并发竞争 CUDA/tokenizer 状态或引发显存尖峰 OOM

#### Scenario: Cold-start bootstrap emits progress heartbeats and preserves error tracebacks
- **WHEN** 全新 Colab 运行时在冷启动期间安装依赖、拉取/编译 `llama-server` 或下载模型权重
- **THEN** 启动脚本周期性输出进度心跳防止 `colab exec` 空闲超时中断，超时或收到终止信号时按进程组终止孤儿进程，并在失败时返回最多 `2000` 字符的脱敏诊断日志

### Requirement: OpenAI and translation-client protocol compatibility
端点 API 网关 SHALL 对上层调用方完全透明地兼容 `vllm` 与 `llamacpp` 后端，保持现有路径、鉴权、Token Usage 统计、超时与请求取消控制及 CSRF 边界不变。

#### Scenario: Streaming chat completions via SSE (`stream: true`)
- **WHEN** 调用方对 `vllm` 或 `llamacpp` 端点发送 `stream: true` 的 `POST /api/v1/endpoints/{id}/chat/completions` 请求
- **THEN** 网关返回 `Content-Type: text/event-stream`，在底层引擎逐 Token 生成过程中实时推送 OpenAI 兼容的 `chat.completion.chunk` 增量 SSE 事件（含最终 `finish_reason`、Token `usage` 及 `data: [DONE]`），且严禁将用户推理内容写入磁盘日志

#### Scenario: Client disconnect or request timeout cancels remote inference cleanly
- **WHEN** 流式或非流式调用方主动断开连接或触发推理超时
- **THEN** 控制面立即向活动中的 `colab exec` 子进程发送取消信号并释放 in-flight 端点租约，使远端 Worker 中止生成且不泄漏占用槽位

#### Scenario: Model discovery endpoint for client connection testing
- **WHEN** 具备 `endpoints:invoke` 权限的客户端调用 `GET /api/v1/endpoints/{id}/models`
- **THEN** 无论底层为 `vllm` 还是 `llamacpp`，API 均返回 HTTP `200` 及包含 `ep.model_name` 的 OpenAI 兼容模型列表

#### Scenario: Scoped CORS for Bearer-authenticated endpoint routes
- **WHEN** 浏览器插件或网页翻译客户端携带 `Authorization: Bearer <key>` 向 `/api/v1/endpoints/{id}/*` 发送 `OPTIONS` 预检或跨域请求
- **THEN** API 返回合适的 `Access-Control-Allow-*` 响应头（`allow_credentials=false`），且不削弱控制面管理接口的 Cookie/CSRF 防护

#### Scenario: Permissive OpenAI chat request fields and thinking-mode control
- **WHEN** 客户端向 `/chat/completions` 发送包含 `role: "developer"`/`"tool"`、文本片段数组、空 system prompt、显式 `null` 的 `max_tokens`/`temperature`、`max_completion_tokens`、`top_p`、`stop`、`frequency_penalty`、`presence_penalty` 或 `enable_thinking: false` 的请求
- **THEN** API 正常接收并标准化文本与字段别名，将兼容的采样与思考模式参数透明转发至 `vllm` 或 `llamacpp` 引擎

### Requirement: Client 4xx error isolation and reduced per-request transport overhead
Malformed or oversized user inference requests SHALL NOT trigger the remote worker health circuit breaker, and routine inference calls SHALL minimize synchronous Colab CLI round-trips.

#### Scenario: Remote 4xx client error does not count toward circuit breaker
- **WHEN** the remote worker returns HTTP `400` or `422` for an invalid user input (e.g., prompt exceeding `max_model_len`)
- **THEN** the Control Plane returns HTTP `400`/`422` to the caller without incrementing `health_failures` or draining an always-on endpoint

#### Scenario: Remote request/response temp file cleanup does not block HTTP response
- **WHEN** an inference request completes downloading the response JSON from Colab
- **THEN** the Control Plane returns the inference response immediately while executing remote temporary file cleanup asynchronously (still tracked for graceful shutdown)

### Requirement: Copyable OpenAI Base URL and translation-client snippets
The Console SHALL provide a dedicated OpenAI Base URL copy bar (`/api/v1/endpoints/{id}` without trailing `/chat/completions`) and accurate code/plugin configuration snippets matching the endpoint's lifecycle mode.

#### Scenario: Copy Base URL for translation plugins
- **WHEN** a user views an `llm` endpoint's integration panel
- **THEN** the UI shows separate copy controls for **OpenAI Base URL** (`.../api/v1/endpoints/{id}`), **Model ID** (`ep.model_name`), and full request examples reflecting whether the endpoint is `always_on` or `scale_to_zero`

### Requirement: Concurrent per-endpoint inference without single-account CLI serialization bottleneck
系统 SHALL 允许针对已预热端点的受控并发推理请求并行抵达远端引擎并发槽位，避免在整次推理期间被粗粒度的单账号凭证锁串行阻塞，同时维持凭证落盘加密与端点级并发上限保护。

#### Scenario: Concurrent chat requests utilize remote `llama-server` / `vllm` parallel slots
- **WHEN** 两个及以上并发 `/chat/completions` 请求同时到达配置了 `parallel_slots >= 2` 的已预热 Colab 端点
- **THEN** 每次推理 CLI 调用在独立临时 tmpfs 凭证快照中执行（仅在短时解密与必要 token 回写窗口持有账号锁），受端点并发信号量限制，超出容量时返回结构化 `429`/`503` 背压响应

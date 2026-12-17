# Proposal

## Why

GPU.Boats 目前的 Model Endpoints 仅支持按需休眠（Scale-to-Zero），且在 Pydantic、SQLite 与调度器三层硬编码了最长 15 分钟空闲释放（`idle_ttl_seconds <= 900`）和 1–2 小时单次会话强制回收（`max_session_seconds <= 7200`）。对于部署在 Google Colab T4 上的轻量翻译/对话常驻 API，频繁冷启动（数分钟）和强制踢出严重影响可用性；同时，端点模型选择器直接复用批处理目录的 35 款模型，经 Hugging Face 实时元数据核查，其中 28 款在 T4 上会直接失败（假 AWQ 量化、不存在/401 仓库、缺少 `trust_remote_code`、参数虚标/OOM），且远端 Worker 与 OpenAI 协议实现无法直接兼容沉浸式翻译、Bob、Pot 等主流翻译客户端。

## What Changes

- **Colab 常驻 API 生命周期（Always-On）**：
  - 为 `model_endpoints` 新增 `lifecycle_mode`（`scale_to_zero | always_on`）、`keep_warm_active`、`pause_reason`、`last_keepalive_at`、`max_model_len`、`rewake_attempts` 与 `next_rewake_at` 字段；放宽按需模式 `idle_ttl_seconds` 上限（至 `7200` 秒），并在常驻激活态下全面跳过 `find_stale_endpoints`、`reap_stale_endpoints` 与 `_acquire_invoke_lease` 三处空闲/会话超时强杀。
  - 新增周期性轻量 `/healthz` 保活探针（写入独立 `last_keepalive_at`，绝不污染 CU 计费游标 `last_health_at`），对抗 Colab 空闲回收；当 Colab 约 12 小时强制回收 VM 时，通过受限 `list_sessions` 缺席核验避免误冻结账号，并按指数退避（上限 3 次）自动重建自愈。
  - 将单端点 `worker_token`（绑定 `lease_epoch` 与 `provider_runtime_id`）持久化至 AES-256-GCM `CredentialVault`，使 Control Plane 重启时无需强杀正在服务的 Colab 运行时。
  - 新增 `PATCH /api/v1/endpoints/{id}` 接口，允许在线切换常驻/按需、暂停/恢复、调整日 CU 预算，并锁保护运行中不可变的模型/显卡参数。
  - 维持硬安全护栏：触发日/月 CU 预算或 `gpu_kill_switch` 时立即休眠并置 `keep_warm_active = false`（日预算熔断后保持休眠，由用户手动恢复/提额，防止遗忘连续多日烧毁余额）。
- **自定义 Hugging Face 模型一级入口 + 实时 T4 预检（Pre-flight）**：
  - 新增 `POST /api/v1/endpoints/preflight`，升级 HF Hub 元数据抓取（支持同源 `huggingface.co` 307 重定向、并发抓取 `/api/models/{id}` 与 `config.json`，解析 `quantization_config`、`auto_map`、`gated`、`text_config`、`max_position_embeddings`、`safetensors.parameters` 与 `siblings`）。
  - 按 Colab T4 实际可用显存（`15.0 GiB`、`gpu_memory_utilization=0.88` 约 `13.2 GiB`）计算权重与 KV Cache，推荐安全 `max_model_len`，并在预检与创建期确定性拦截：未量化仓库强传 `awq`、T4 不支持的 `fp8`/`bf16`/`mxfp4`、`auto_map=True`（与 `trust_remote_code=False` 冲突）、Gated 仓库、能力与仓库架构错配（GGUF/Diffusers/Whisper/Embedding-LLM 错配）及必然 OOM。
  - 将前端端点页重构为「自定义 HF 模型 ID + 实时预检」为主入口，精简内置预设为经 HF 实时核验的少量 T4 稳定模型，并修复 `QuickStartView` 盲传 `awq` 及错误的 `t4Fit` 标注。
- **远端 T4 Worker 加固与 OpenAI 翻译客户端兼容**：
  - 将 LLM 远端推理从非线程安全的离线 `vllm.LLM.generate()` + 手动拼接字符串升级为环回地址 `127.0.0.1` 的 `vllm serve` 子进程（下发 `max_model_len`、`gpu_memory_utilization=0.88`、`enforce_eager=True`、`dtype=half`），天然获得线程安全、连续批处理、原生 `chat_template`、真实 token 统计与 `finish_reason`；Embedding/Rerank 加 `threading.Lock` 并显式使用 `float16`。
  - 补齐 OpenAI / 翻译插件关键协议：`stream: true` 兼容 SSE 响应、`GET /api/v1/endpoints/{id}/models`、仅限 Bearer 端点路由的 CORS 与 `OPTIONS` 预检、放宽 `ChatMessage`/`EndpointChatRequest`（支持 `developer`/`tool` 角色、多模态文本数组、`null` 参数、`top_p`/`stop`/`max_completion_tokens`/`enable_thinking`），以及 4xx 客户端错误不触发端点熔断、异步化远端临时文件清理以降低每请求 CLI 延迟。
  - 修复前端 `endpoints:manage` 权限判断 Bug、展示 `last_error` / 常驻子状态与独立 OpenAI Base URL 复制栏，并修复 CLI `endpoints wake` 30 秒超时问题与补齐编辑/创建命令。

## Capabilities

### New Capabilities

- `endpoint-always-on-lifecycle`: Google Colab 常驻 API 生命周期管理，涵盖运行模式切换、手动暂停与恢复、防计费游标污染的轻量保活、Colab VM 回收后的非冻结自愈、Vault 加密令牌重启保活、日/月预算与 KillSwitch 硬熔断，以及端点在线编辑（`PATCH`）。
- `endpoint-model-preflight`: 以用户自定义 Hugging Face 模型 ID 为核心的部署前兼容性预检与创建期硬护栏，覆盖 HF 仓库元数据解析、真实量化格式识别、Colab T4 15 GiB 显存与安全上下文长度计算、能力/架构匹配校验，以及精简已验证 T4 快捷预设。
- `endpoint-openai-serving`: 面向翻译与轻量对话场景的 T4 稳定推理 Worker（环回 `vllm serve` 与加锁 FP16 SentenceTransformers）及 OpenAI 生态客户端协议兼容（SSE 流式、`/models` 发现、端点级 CORS、完整聊天采样参数与思考开关控制、错误隔离与请求链路减负）。

### Modified Capabilities

<!-- 项目为首次初始化 OpenSpec，尚无已归档基线 specs，所有能力均作为新能力声明。 -->

## Impact

- **后端核心**：`src/gpu_boats/models.py`、`src/gpu_boats/storage.py`、`src/gpu_boats/endpoints.py`、`src/gpu_boats/estimator.py`、`src/gpu_boats/services.py`、`src/gpu_boats/api.py`、`src/gpu_boats/app.py`、`src/gpu_boats/scheduler.py`、`src/gpu_boats/config.py`、`src/gpu_boats/webhooks.py`、`src/gpu_boats/cli.py`。
- **前端界面**：`web/src/components/EndpointsView.tsx`、`web/src/components/QuickStartView.tsx`、`web/src/components/IntegrationsView.tsx`、`web/src/App.tsx`、`web/src/lib/api.ts`、`web/src/lib/billing.ts`、`web/src/lib/i18n.ts`。
- **测试与文档**：`tests/test_endpoints.py`、`tests/test_qa_regressions.py`、`tests/test_v0_2_estimator_and_cli.py`、`tests/test_api.py`、新增常驻自愈与 preflight 专项单测，以及 `docs/guide/04-model-endpoints.md`。
- **范围边界（本期不做）**：不针对非 Colab 平台（AutoDL/RunPod/SSH/CompShare/Modal）做常驻专项适配；不引入 Gated 仓库的 `HF_TOKEN` 透传流程；暂不新增 FastMCP 端点工具集。

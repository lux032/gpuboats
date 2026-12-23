# Proposal

## Why

GPU.Boats 的模型端点页（`EndpointsView`）仍沿用早期面向单卡 T4 的「一句话填空」表单与同步阻塞唤醒流程，导致用户无法便捷编排多档抢卡阶梯（缺失已在开源画室验证的 `A100 标准/High-RAM`、单卡快蹲退避、实时抢卡/启动日志、零 CU 取消与故障恢复），也无法直观选择计算卡型号、动态适配大卡的每日 CU 上限与统一休眠保卡策略；同时存在 HF 输入格式非法时静默跳过预检、`max_session_seconds` 硬编码 3600 秒强杀、长休眠缺少 Colab 心跳保活以及大模型冷启动触发 240s 前端超时等实质缺陷。有必要将开源画室已验证的抢卡与可观测能力下沉为全站统一底座，并整体重构模型端点工作台。

## What Changes

- **结构化模型端点部署工作台（替代一句话填空卡片）**：
  - 左侧按「① 模型与协议 → ② 算力账号与抢卡阶梯（一等展开）→ ③ 休眠策略 / 每日 CU 护栏 / 定时开服 → ④ 引擎高级参数」分步排布，右侧常驻实时摘要、费率区间估算与一键操作（「创建端点 (0 CU)」/「创建并立即抢卡启动」）。
  - 新建工作台协议聚焦 `LLM（对话与翻译）`、`Embedding（语义向量）` 与 `Rerank（搜索精排）`（开源生图由独立的「开源画室」承接；端点列表仍兼容展示既有非托管 `image` 端点）。
  - 自定义 Hugging Face 模型输入支持自动清洗完整 HF URL 与首尾空白，格式非法时提供即时行内提示并禁用提交，避免触发未预检的 `422 model_name` 报错。
- **一次探测输出全卡型预检矩阵与按实得卡自适应上下文**：
  - `POST /api/v1/endpoints/preflight` 在单次 HF 探测内评估目标账号的全部候选 GPU，返回 `accelerator_matrix`（每张卡的兼容/风险/OOM 状态、显存余量、安全上下文长度与费率），并将 GGUF 四档策略推荐从硬编码 T4 泛化为面向目标基准卡。
  - 在保持权重 OOM / 架构不兼容 / 假量化 / gated 等确定性硬拦截不变的前提下，支持跨显存梯度抢卡阶梯（如 `A100 -> L4`）：创建/更新时由服务端持久化受保护的各卡型安全上下文上限映射，抢卡落地启动 `vllm`/`llama-server` 时按 `active_accelerator` 自动封顶上下文长度（不委屈大卡，也不致小卡 OOM）。
- **抢卡流程、异步唤醒与运行态可观测全面对齐开源画室**：
  - 在端点新建与编辑流程中完整透传 `HuntingLadderEditor` 全部已验证能力（`A100 标准/High-RAM`、切档冷却、含 `单卡快蹲 15/20/30s` 的轮次退避预设与自定义、最长蹲卡时长、面向文本/大模型的快捷策略模板，以及每档实时显存余量徽章），移除与之冲突的独立 GPU 下拉框。
  - `POST /api/v1/endpoints/{id}/wake` 新增可选 `wait` 查询参数（默认 `true` 保持向后兼容 CLI 与现有调用方；`wait=false` 完成前置校验与原子占位后立即返回并在后台执行抢卡与冷启动），彻底消除大模型下载超过 240s 的前端超时。
  - 新增 `GET /api/v1/endpoints/{id}/logs`，复用通用 `get_endpoint_runtime_logs` 并在控制面事件与阶段详情中按实际引擎区分 `vLLM` / `llama.cpp` / `SentenceTransformers` / `ComfyUI` 文案；运行态控制台补齐实时日志抽屉/面板、定时开服（SGT/JST）、零 CU 取消蹲卡以及 `error/frozen` 状态的停机核查恢复与账号解冻入口。
- **统一休眠保卡策略与动态每日 CU 护栏**：
  - 统一「空闲自动休眠时长」选项（`5m / 15m / 30m / 1h / 2h / 4h 保卡推荐 / 6h / 12h / 不自动休眠（24h 常驻自愈）`），前端不再硬编码 `max_session_seconds: 3600`（自动对齐 `>= 43200`）。
  - 后端对 `idle_ttl_seconds > 1800` 的 `scale_to_zero` 端点在空闲未超时期间也发送轻量 `/healthz` 保活心跳，防止被 Colab 原生空闲机制提前断连，超时后仍照常休眠归零 `0 CU`。
  - 每日 CU 护栏支持根据当前抢卡阶梯动态计算费率区间、预计可在线时长与 4 档情境快捷筹码，并将 `max_daily_cu` 上限由 `500` 放宽至 `1000` 以覆盖 H100 全天运行。

## Capabilities

### New Capabilities

<!-- 本次重构增强并统一既有三项核心能力，无需引入平行重复的新能力边界 -->

### Modified Capabilities

- `endpoint-model-preflight`: 升级预检为单次探测输出全卡型适配矩阵（`accelerator_matrix`）、泛化 GGUF 多卡推荐、允许非确定性上下文差异经服务端按实得卡安全封顶，并将前端新建入口重构为结构化部署工作台（聚焦 LLM/Embedding/Rerank 并支持 HF URL 自动清洗）。
- `gpu-preemption-hunting`: 将开源画室已验证的抢卡编排（含单卡快蹲退避 `>= 15s`、大模型策略模板、每档显存状态）升级为模型端点新建与编辑的一等流程，新增非阻塞异步唤醒（`wait=false`）、通用端点实时日志接口（`GET /api/v1/endpoints/{id}/logs`）、按实得卡型自适应 `max_model_len` 封顶以及故障核查恢复入口。
- `endpoint-always-on-lifecycle`: 统一空闲自动休眠（`0` 或 `60..43200` 秒）与 24h 常驻自愈的控制台心智，放宽 `max_daily_cu` 上限至 `1000` 并按抢卡阶梯动态联动预算估算，补齐长空闲保卡期间的 Colab 轻量保活心跳、修复 `max_session_seconds` 截断并暴露端点级定时开服配置。

## Impact

- **Backend**:
  - `src/gpu_boats/models.py`: 扩展 `EndpointPreflightRequest`/`EndpointPreflightResponse`（候选卡列表、`accelerator_matrix`、通用多卡推荐）、放宽 `max_daily_cu` 上限至 `1000.0`、在服务端受保护 `engine_config` 键集合中增加 `tier_max_model_lens`、新增通用端点运行日志响应或复用 `EndpointRuntimeLogsResponse` 别名。
  - `src/gpu_boats/estimator.py`: 在 `preflight_endpoint_model` 中一次探测评估全部候选 GPU 生成 `accelerator_matrix`，泛化 GGUF 推荐算法以支持任意目标 GPU 显存上限。
  - `src/gpu_boats/services.py`: `create_endpoint`/`update_endpoint` 复用一次预检产出的多卡矩阵避免重复请求 HF，坚持硬拦截权重 OOM/架构不兼容，并持久化 `tier_max_model_lens`；新增 `wake_endpoint(..., wait: bool = True)` 与 `get_endpoint_runtime_logs(endpoint_id, ...)`。
  - `src/gpu_boats/endpoints.py`: `wake(..., wait=False)` 异步启动通道、`_wake_unlocked` 按 `active_accelerator` 离线安全封顶 `max_model_len` 并记录日志、长空闲保卡（`idle_ttl_seconds > 1800`）轻量 `/healthz` 心跳、修复通用端点阶段文案硬编码 `"ComfyUI"`。
  - `src/gpu_boats/api.py`: `POST /api/v1/endpoints/{endpoint_id}/wake` 支持 `?wait=true|false`；新增 `GET /api/v1/endpoints/{endpoint_id}/logs`。
- **Frontend**:
  - `web/src/components/EndpointsView.tsx`（及可拆分的新建工作台/运行详情子组件）: 重构为双栏结构化部署工作台与运行态控制台（含实时日志、定时开服、异常恢复与账号解冻）。
  - `web/src/components/HuntingLadderEditor.tsx`: 支持自定义策略模板注入、单档显存兼容性徽章及一键移除不兼容档位。
  - `web/src/lib/api.ts` & `web/src/lib/billing.ts`: 接入 `wakeEndpoint(id, { wait })`、`getEndpointLogs`、多卡预检类型与按阶梯费率区间估算工具函数。
- **Tests**: 扩展 `tests/test_colab_always_on_and_preflight.py`、`tests/test_gpu_hunting.py`、`tests/test_gguf_and_llamacpp.py`、`tests/test_telegram_and_live_logs.py` 及前端类型/构建检查，保持全部既有同步 `/wake` 与预检测试零回归。

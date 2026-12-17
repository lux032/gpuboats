# 变更提案（Proposal）

## Why

当前 Colab 模型 API 部署平台的推理 Worker 仅支持 `vLLM` 和 `SentenceTransformers`，导致在部署 `tencent/Hy-MT3-7B-GGUF` 等合法 GGUF 量化模型仓库时，预检会出现 `CAPABILITY_MODEL_MISMATCH`（不支持 GGUF）、误按 FP16 参数量估算导致的假 `OOM`，且无法选择仓库内具体的 GGUF 量化文件。将平台升级为支持多推理后端的通用模型部署平台并引入具备 CUDA 加速能力的 `llama.cpp`（`llama-server`）后端，可以在 16GB 显存的 NVIDIA T4 上稳定部署 7B+ 量化模型，同时不引入任何针对单一模型的硬编码兼容逻辑。

## What Changes

- **通用 Hugging Face 仓库与 GGUF 探测**：升级 HF 探测模块，通过 `/api/models/{id}?blobs=true` 与 `/tree/{rev}` 获取完整文件列表、精确字节大小及 LFS 校验信息；识别 SafeTensors、GGUF、AWQ、GPTQ、FP8 等权重格式；自动解析 GGUF 量化类型（`Q4_K_M`、`Q5_K_M`、`Q6_K`、`Q8_0`、`IQ*` 等）；聚合分片 GGUF 文件（`*-00001-of-0000N.gguf`）并校验完整性；区分主模型权重与 `mmproj` / `imatrix` 等辅助文件；通过有界 HTTP Range 请求读取 GGUF 二进制头元数据（架构、层数、KV 头数、head_dim、原生上下文、chat template）；支持固定仓库 `model_revision`（commit SHA）保证可复现。
- **分后端显存预检、三级风险分层与 T4 四档智能推荐**：淘汰“参数量 × 固定精度”的粗略估算，改为按推理后端与实际权重格式综合计算显存账本（实际权重大小、GPU offload 权重占用、KV Cache 精度/上下文/并发槽位占用、CUDA Runtime 开销、推理计算缓冲区、可用显存与安全余量）。严格区分确定性不兼容（硬拦截，不可绕过）与非确定性风险（允许用户知情后勾选试部署）；OOM 时给出可执行调优建议；面向 T4 16GB 动态生成「极速 / 均衡 / 质量 / 极限」四档量化推荐策略。
- **可解释的智能推理后端路由（`engine="auto"`）**：根据模型格式、任务能力与目标 GPU 架构自动选择后端（GGUF → `llamacpp`，SafeTensors/AWQ/GPTQ → 经硬件兼容校验后走 `vllm`，Embedding/Reranker → 现有 `SentenceTransformers`），严格拦截 T4 不支持的原生 BF16/FP8，返回可解释推荐理由，并在多格式仓库中允许用户自由切换格式与后端。
- **新增 CUDA `llama.cpp` Worker 后端（`llamacpp`）**：在现有 Colab 回环 Worker 中新增独立的 CUDA `llama-server` 推理后端，自动检测 CUDA 与 GPU 架构（支持 T4 SM 7.5 及以上显卡）；优先使用缓存或固定版本的预编译 CUDA 二进制，不兼容时自动降级为带心跳输出的源码编译；支持 GGUF（含分片）下载、缓存与完整性校验；默认尽可能全层加载至 GPU（`-ngl`），支持配置 offload 层数、上下文长度、并发槽位、Batch/uBatch Size、KV Cache 精度与原生 tokenizer/chat template（`--jinja`）；具备健康检查、启动超时、异常退出检测、优雅停止与进程组资源清理，并对 OOM / 不支持架构 / 量化类型给出明确错误提示。
- **端到端真流式 SSE、请求取消与并发槽位优化（方案 1A）**：升级 OpenAI 兼容 `/chat/completions` 网关与 Colab 通道，通过 `colab exec` 逐行透传真实增量 SSE 分片（真正降低 TTFT，且推理文本不落盘日志），支持客户端断连实时取消与超时中止；细化 `CredentialVault` 单账号锁粒度，让同账号并发推理请求能够并行利用远端 `llama-server` / `vLLM` 并发槽位，并保持既有路径、鉴权、Token Usage 统计与统一错误响应完全透明兼容。
- **复用 Colab 生命周期管理与向后兼容持久化**：SQLite `model_endpoints` 执行幂等 v4 迁移，扩展 `engine='llamacpp'` 并新增可空列 `model_file` 与 `engine_config_json`；无缝复用 `EndpointManager` 的常驻保活、按需休眠、CU 预算/日上限、断线自愈、状态同步、重启恢复、日志脱敏与部署失败清理机制，不破坏现有 vLLM 与 SentenceTransformers 端点。
- **前端一句话部署面板改造**：保留既有视觉风格与一句话新建体验，输入 GGUF 仓库时自动识别格式并推荐 `llamacpp` 与理由，展示各量化版本文件大小、预计显存与剩余显存、安全上下文长度、T4 四档策略与一键应用推荐参数，严格区分「已实测 / 理论兼容 / 试部署风险 / 不兼容」状态，并根据当前引擎动态切换高级参数（绝不将 vLLM 专属参数套用到 `llamacpp`）。
- **本机部署更新与真实 T4 全套验收**：完成单测与回归门禁后，更新本机已部署的 `gpu-boats` Docker 容器（保留 `gpu_boats_data` 数据卷与已登录算力账号），在真实 Colab T4 环境对 `tencent/Hy-MT3-7B-GGUF`（Q4_K_M / Q8_0、4096 / 8192 上下文、中日英互译、流式与非流式、常驻与休眠、异常退出自愈、CU 上限停止、OOM 错误处理及 vLLM/SentenceTransformers 回归）执行实测并记录完整指标，未实测项绝不标记「已验证」。

## Capabilities

### New Capabilities

_（无独立新增能力目录——所有新增行为均收敛扩展至现有 3 个持久化端点能力规格中。）_

### Modified Capabilities

- `endpoint-model-preflight`：扩展 Hugging Face 探测至 GGUF 文件/分片/头元数据与多格式仓库；重构为分后端显存账本、T4 四档动态推荐、可解释 `auto` 后端路由、三级风控分类（硬拦截 vs 试部署风险）与严格实测验证状态。
- `endpoint-openai-serving`：新增 CUDA `llama-server`（`llamacpp`）远端 Worker 后端（与 `vllm`/`SentenceTransformers` 并存）；将 `/chat/completions` 升级为端到端真流式 SSE + 客户端断连取消/超时控制；优化凭证锁粒度以支持端点级并发槽位调用。
- `endpoint-always-on-lifecycle`：扩展持久化配置（`engine='llamacpp'`、`model_file`、`engine_config_json`、固定 `model_revision`）与 SQLite v4 幂等迁移，确保 `llamacpp` 端点完整复用常驻保活、按需休眠、CU 计量与预算停止、自愈、重启恢复与 fail-closed 失败清理。

## Impact

- **后端模块**：`src/gpu_boats/models.py`、`src/gpu_boats/storage.py`（v4 迁移）、`src/gpu_boats/gguf_probe.py`（新建并登记至 `tach.toml`）、`src/gpu_boats/estimator.py`、`src/gpu_boats/endpoints.py`、`src/gpu_boats/services.py`、`src/gpu_boats/api.py`、`src/gpu_boats/security.py`、`src/gpu_boats/providers/colab.py`、`src/gpu_boats/providers/_exec.py`、`src/gpu_boats/cli.py`。
- **前端模块**：`web/src/lib/api.ts`、`web/src/components/EndpointsView.tsx`、`web/src/components/QuickStartView.tsx`、`web/src/lib/i18n.ts`。
- **测试与文档**：`tests/test_endpoints.py`、`tests/test_colab_always_on_and_preflight.py`、`tests/test_v0_2_estimator_and_cli.py`、`tests/test_api.py`，新增 GGUF 探测/显存估算/智能路由/真流式取消/`llamacpp` Worker 单元测试，以及使用文档与 T4 真机实测报告。
- **本机服务更新**：通过 `compose.yaml` 重建并滚动更新本机已部署的 `gpu-boats` 容器（保留 `gpu_boats_data` 数据卷与已登录算力平台账号），用于真实 T4 环境验收测试。

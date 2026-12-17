# endpoint-model-preflight Specification

## Purpose

Replaces unreliable hardcoded model catalogs with a custom-first Hugging Face model selection workflow backed by live pre-flight compatibility inspection, deterministic creation-time guardrails for Google Colab T4 (15.0 GiB usable VRAM, SM 7.5), and a slim set of live-verified T4 presets.

## Requirements

### Requirement: Live endpoint pre-flight compatibility check
系统 SHALL 提供 `POST /api/v1/endpoints/preflight` 接口，在创建端点前对目标 Hugging Face 仓库、可选 `model_revision`/`model_file`、`capability`、`accelerator`、`quantization`、`engine` 及运行时参数执行实时预检，并返回兼容性状态、验证层级、不可绕过的确定性 `blockers`、可确认试部署的 `risks`、`warnings`、识别到的仓库格式、GGUF 量化变体列表、后端路由理由、显存明细与推荐参数。

#### Scenario: Valid custom Hugging Face model with case-mismatched repo ID
- **WHEN** 用户提交一个大小写与 Hugging Face 规范名称不一致的合法仓库 ID（触发 `huggingface.co` 返回 HTTP `307`）
- **THEN** 预检器仅在 `https://huggingface.co` 同源内跟随有界重定向（`<= 3` 跳），并发拉取 `/api/models/{id}?blobs=true`、必要时的仓库文件树及 `config.json`，返回准确的规范仓库名与适配状态

#### Scenario: Inspect a GGUF repository with multiple quantization variants
- **WHEN** 预检器在 `T4` 上以 `capability="llm"` 和 `engine="auto"` 探测包含多个 GGUF 文件的仓库（如 `tencent/Hy-MT3-7B-GGUF`）
- **THEN** 预检器列出每个主 GGUF 量化变体（`IQ2`、`Q4_K_M`、`Q8_0` 等）及其真实字节/GiB 大小，将 `mmproj`/`imatrix` 等辅助文件与主权重分离，提取 GGUF 元数据（架构、层数、KV 头数、head_dim、原生上下文与 chat template），将 `detected_revision` 固定为仓库 commit SHA，推荐 `engine="llamacpp"` 并附可解释理由，且基于选中 GGUF 文件大小而非 FP16 参数量计算显存

#### Scenario: Aggregate sharded GGUF files into a single deployable variant
- **WHEN** Hugging Face 仓库包含分片 GGUF 文件（如 `Model-Q4_K_M-00001-of-00003.gguf` 至 `00003-of-00003.gguf`）
- **THEN** 预检器将全部分片聚合为单一逻辑变体，统计完整总字节大小，记录入口首片路径与分片数量，并校验分片序号完整性（缺失分片时返回确定性硬拦截）

#### Scenario: Multi-format repository allows explicit backend and format selection
- **WHEN** Hugging Face 仓库同时包含 SafeTensors 与 GGUF 权重（例如同时提供 AWQ/GPTQ 或 FP16 与 GGUF 文件）
- **THEN** 预检器报告所有识别到的格式，在 `engine="auto"` 下为目标显卡推荐最合适的后端，并允许用户显式切换选择 `vllm`（SafeTensors/AWQ/GPTQ）或 `llamacpp`（具体 GGUF 文件）

#### Scenario: Detect fake AWQ on an unquantized repository
- **WHEN** 用户对 `config.json` 中没有 `quant_method="awq"` 的 SafeTensors 仓库指定 `quantization="awq"` 执行预检
- **THEN** 预检器返回 `status="incompatible"` 与确定性 `FAKE_QUANTIZATION` 拦截项，说明该仓库并非真 AWQ 预量化，并建议改用 `*-AWQ` 仓库、GGUF 仓库或 `auto`/`fp16`

#### Scenario: Detect T4-incompatible precision, gated access, or custom remote code
- **WHEN** 预检器在 `T4` 上探测到需鉴权（`gated`）仓库、vLLM/SentenceTransformers 下需执行自定义代码（`auto_map`）的仓库，或 T4 硬件不支持的量化精度（vLLM 下的 `fp8`、`mxfp4` 或显式 `bf16`）
- **THEN** 预检器返回 `status="incompatible"` 及明确可操作的确定性拦截码与说明，绝不仅凭权重文件格式就判定可部署

#### Scenario: Detect capability and repository format mismatches
- **WHEN** 预检器在 `llm` 端点收到 Diffusers（`model_index.json`）、Whisper/ASR 或纯 Embedding 仓库，或在 `rerank` 端点收到 CausalLM 仓库，或在纯 GGUF 仓库上强制指定 `engine="vllm"`，或在 `image` 端点收到纯 CausalLM/Embedding 仓库
- **THEN** 预检器返回 `status="incompatible"` 及确定性 `CAPABILITY_MODEL_MISMATCH` 拦截项

#### Scenario: Preflight curated image preset for `capability="image"` across T4, L4, and A100
- **WHEN** 预检器收到 `capability="image"` 与预置模型（`wai-anima`、`anima-turbo`、`wai-illustrious` 或 `qwen-image-2.1`）及目标显卡（如 `T4`、`L4` 或 `A100`）
- **THEN** 预检器不再返回“仅限批处理模板”的硬拦截，而是路由至 `engine="comfyui"` 并返回对应显卡的显存占用明细与推荐运行档位（`Qwen-Image-2.1` 在 `T4` 上标记为 `risky` 低显存告警，在 `L4`/`A100` 上标记为兼容）

### Requirement: Realistic Colab T4 VRAM budget and automatic `max_model_len` sizing
系统 SHALL 按不同推理后端、模型格式与量化方式综合计算显存预算，禁止仅按参数量乘以固定精度估算；预检结果 SHALL 返回包含实际权重大小、GPU offload 权重占用、KV Cache 占用（结合上下文长度、并发槽位与 KV 精度）、CUDA Runtime 开销、计算缓冲区、预计总显存与可用显存安全余量（Colab T4 为 `15.0 GiB`）的明细，并自动推导安全的 `recommended_max_model_len`。

#### Scenario: Model fits T4 weights but native context length is huge
- **WHEN** 预检器在 T4 上探测权重可放入但原生上下文极大的模型（如 `tencent/Hy-MT3-1.8B`、`Qwen/Qwen2.5-7B-Instruct-AWQ` 或 `tencent/Hy-MT3-7B-GGUF` 的 `262144` 上下文）
- **THEN** 预检器返回兼容或提示状态，并依据剩余 KV Cache 空间计算出安全的 `recommended_max_model_len`（如 `4096` 或 `8192`）

#### Scenario: Unquantized 7B+ model overflows T4 VRAM
- **WHEN** 预检器在 `T4` 上探测未量化的 7B+ FP16/BF16 SafeTensors 模型（如 `tencent/Hy-MT3-7B` 或 8.0B 模型）
- **THEN** 预检器返回 `status="incompatible"`（`OOM`），展示预计总显存与 T4 `15.0 GiB` 上限，并给出可执行建议（选用低位量化/GGUF 仓库、降低上下文或升级至 `L4`）

#### Scenario: GGUF model VRAM estimation on T4 uses actual file size and GGUF KV dimensions
- **WHEN** 预检器在 `T4`（`15.0 GiB` 可用）上评估 `tencent/Hy-MT3-7B-GGUF` 的 `Hy-MT3-7B-Q4_K_M.gguf`（~4.79 GiB）或 `Hy-MT3-7B-Q8_0.gguf`（~8.13 GiB）在 `4096` / `8192` 上下文下的显存占用
- **THEN** 预检器依据实际 GGUF 文件大小（乘以 GPU offload 比例）、GGUF 元数据中的层数/KV 头数/head_dim、并发槽位数与 KV 精度（`f16`/`q8_0`/`q4_0`），叠加 `llama.cpp` CUDA Runtime 与计算缓冲开销得出真实显存占用与剩余余量，不再误报 FP16 OOM

#### Scenario: Distinguish deterministic incompatibility from uncertain risk and provide OOM tuning advice
- **WHEN** 某配置存在显存余量偏紧、部分 CPU offload（`n_gpu_layers < total_layers`）、未知/新增 GGUF 架构或头元数据不完整等不确定性风险，或预计显存超出 GPU 预算
- **THEN** 预检器将不确定性风险归入 `risks`（允许用户主动选择试部署，绝不伪造 `verified` 状态），并在 OOM 时给出具体调优建议（降低上下文长度、减少并发槽位、KV 改用 `q8_0`/`q4_0`、换更低位量化或启用部分 CPU offload）

### Requirement: Creation-time validation guardrails
`POST /api/v1/endpoints` 与变更运行时参数的 `PATCH /api/v1/endpoints/{id}` SHALL 在持久化前执行确定性兼容校验，覆盖 HF 仓库 ID 格式、revision 固定校验、引擎与格式匹配、GGUF `model_file` 校验、显卡与量化兼容性（拦截 T4 非 GGUF 后端的 `fp8`/`bf16`）以及各引擎参数上下界。

#### Scenario: Reject BF16 or FP8 quantization on T4 at creation time
- **WHEN** 调用方在非 GGUF 后端以 `accelerator="T4"` 且 `quantization="bf16"` 或 `"fp8"` 调用 `POST /api/v1/endpoints`
- **THEN** API 返回 HTTP `422`（`UNSUPPORTED_QUANTIZATION`）拒绝创建

#### Scenario: Reject pre-flight blockers on endpoint creation unless offline fallback
- **WHEN** 调用方提交的模型触发确定性 HF 预检硬拦截（如 404 不存在、gated 仓库、vLLM 需 `auto_map`、假 AWQ、T4 FP8/BF16、格式/能力不匹配、GGUF 缺分片或硬 OOM），即使附带 `allow_risky_deploy=true`
- **THEN** API 一律返回 HTTP `422` 与结构化错误详情并拒绝创建；仅当 HF Hub 临时不可达时，降级执行本地确定性校验并给出告警

#### Scenario: Allow opt-in trial deployment only for non-deterministic risks
- **WHEN** 预检无确定性 `blockers` 但存在非确定性 `risks`（如显存余量偏紧、部分 CPU offload 或未验证 GGUF 架构）
- **THEN** `POST /api/v1/endpoints` 默认返回 HTTP `422`（`RISKY_DEPLOYMENT_CONFIRMATION_REQUIRED`），仅当调用方显式传入 `allow_risky_deploy=true` 时允许创建试部署端点

### Requirement: Custom-first model picker and slim verified T4 presets
控制台端点新建页面 SHALL 保留现有视觉风格与一句话部署体验，同时将自定义 HF 模型入口升级为支持多后端与 GGUF 量化选择的一等流程，严格区分已实测、理论兼容与不兼容状态，并按当前推理引擎动态渲染专属高级参数。

#### Scenario: User enters any custom Hugging Face model ID directly
- **WHEN** 用户在端点新建面板输入任意 Hugging Face 仓库 ID（SafeTensors 或 GGUF，如 `tencent/Hy-MT3-7B-GGUF`）
- **THEN** 前端触发防抖实时预检，自动识别格式与推荐推理引擎及理由，展示显存占用/剩余余量与拦截/风险/提示；对 GGUF 仓库展示可选量化文件列表、实际文件大小、预计可用上下文、T4 推荐策略与「一键应用推荐参数」按钮，并将高级参数区动态切换为对应引擎专属参数（不将 vLLM 参数套用到 `llamacpp`）

#### Scenario: Slim verified T4 presets and sanitized QuickStart handoff
- **WHEN** 用户打开精选预设或从快速开始跳转「部署为端点」
- **THEN** 面板仅将真实 T4 实测通过的条目展示为「已实测（`verified`）」，未实测模型与 GGUF 文件绝不标记「已实测」，且所有预填跳转立即触发实时预检校验

### Requirement: Explainable intelligent backend routing (`engine="auto"`)
当选择 `engine="auto"` 时，系统 SHALL 基于探测到的仓库格式、任务能力与目标 GPU 架构确定性地路由至最合适的推理后端，并返回解析后的引擎及可读推荐理由。

#### Scenario: Route GGUF LLM repositories to `llamacpp`
- **WHEN** `engine="auto"` 且 `capability="llm"` 指向包含 GGUF 权重的仓库
- **THEN** 路由模块选择 `llamacpp`，并返回推荐理由说明 GGUF 量化模型应由 CUDA `llama.cpp` 后端推理

#### Scenario: Route SafeTensors/AWQ/GPTQ LLM repositories to `vllm` with GPU checks
- **WHEN** `engine="auto"` 且 `capability="llm"` 指向与目标 GPU 架构兼容的 SafeTensors / AWQ / GPTQ 仓库
- **THEN** 路由模块选择 `vllm` 并说明检测到的精度/量化适配情况；若在 T4（SM 7.5）上遇到纯 FP8 仓库，则明确判定硬件不兼容而非盲目路由

#### Scenario: Route Embedding and Reranker repositories to SentenceTransformers
- **WHEN** `capability` 为 `"embedding"` 或 `"rerank"`
- **THEN** 路由模块沿用现有 `SentenceTransformers` 后端，不破坏已有向量与精排模型部署

#### Scenario: Route `capability="image"` endpoints to `comfyui`
- **WHEN** `engine="auto"` 且 `capability="image"` 指向受支持的开源生图预设或兼容生图仓库
- **THEN** 路由模块选择 `comfyui` 并返回可读理由，说明该端点将通过远端无头 ComfyUI 引擎提供文生图与图生图服务

### Requirement: Dynamic T4 16GB quantization recommendation profiles
面向 NVIDIA T4（`15.0 GiB` 可用显存）的 GGUF 部署，预检模块 SHALL 基于实际量化文件大小、KV 元数据与显存预算动态计算推荐方案，禁止按固定参数量阈值硬编码可部署性。

#### Scenario: Generate four-tier T4 recommendations across available GGUF variants
- **WHEN** 预检器在 `T4` 上探测包含多个量化文件的 GGUF 仓库
- **THEN** 系统动态计算最多四档适用策略——`speed`（极速优先：较小/低位量化）、`balanced`（均衡优先：如 Q4_K_M / Q5_K_M 兼顾质量与上下文）、`quality`（质量优先：显存与上下文允许下优先 Q6_K / Q8_0）与 `extreme`（极限部署：通过降低上下文、并发或部分 CPU offload 尝试更大版本，并明确提示性能损失），每档均绑定具体 `model_file` 与推荐参数

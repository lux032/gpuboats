# Spec Delta

## MODIFIED Requirements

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

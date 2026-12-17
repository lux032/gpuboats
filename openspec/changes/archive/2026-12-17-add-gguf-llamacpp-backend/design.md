# 技术设计文档（Design）：多推理后端与 GGUF / llama.cpp 支持

## Context

变更背景与业务目标参见 [proposal.md](./proposal.md)。

实施前对现有代码库与运行环境的审计基线：
- **HF 探测与预检（`src/gpu_boats/estimator.py`）**：`fetch_hf_model_metadata()` 请求 `/api/models/{id}` 时未传 `?blobs=true`（缺失文件字节大小与 LFS OID），忽略了 HF 返回的 `gguf` 元数据对象；遇纯 GGUF 仓库直接追加 `CAPABILITY_MODEL_MISMATCH`；缺失 `safetensors.parameters` 时错误回退为 `params_b * 2.0`（按 FP16 计算显存）。
- **模型与数据库约束（`models.py`、`storage.py`）**：`EndpointEngine` 仅包含 `auto | vllm | strata | magnitude`，SQLite `model_endpoints` 表存在对应的 `CHECK(engine IN (...))` 约束，且无 `model_file` 与引擎专属配置持久化字段。
- **Colab 回环 Worker 与生命周期（`endpoints.py`）**：`_build_remote_worker_script()` 在 Colab VM 内启动仅监听 `127.0.0.1:18491` 的 HTTP 代理（带 `X-Worker-Token` 鉴权），并托管 `vllm serve` / `strata` / `magnitude` / `SentenceTransformers`。`EndpointManager` 已完整实现常驻保活、按需休眠、CU 计费与日/月预算上限、Vault Token 重启恢复、有限次指数退避自愈及 fail-closed 失败清理。
- **网关流式与凭证锁（`api.py`、`endpoints.py`、`providers/colab.py`、`security.py`）**：当前 `/chat/completions` 在 `stream=true` 时仍是同步等待完整 `resp.json` 下载后伪造 2 个 SSE 分片；且 `CredentialVault.isolated_env()` 在整个 `colab` 子进程期间持有单账号锁，导致同账号并发请求串行排队。
- **本机运行环境（`compose.yaml`）**：当前宿主机运行着 `gpu-boats` 容器（`granian --workers 1`，持久化数据卷 `gpu_boats_data` 中已保存已登录的算力账号与数据库），支持更新镜像后直接执行真实 T4 验收测试。
- **模块边界门禁（`tach.toml`）**：项目强制检查无环依赖（`gpu_boats.estimator` 仅依赖 `gpu_boats.models`；`gpu_boats.endpoints` 依赖 `config`、`estimator`、`models`、`providers`、`security`、`storage`），新增模块必须显式登记到 `tach.toml`。

## Goals / Non-Goals

**Goals：**
- 构建通用、零模型硬编码的 HF 格式探测、分后端显存估算与智能路由引擎。
- 将 CUDA `llama-server`（`llamacpp`）作为一等推理后端接入现有回环 Worker，支持 T4（SM 7.5）及更高架构 GPU，并 100% 复用 `EndpointManager` 生命周期管理。
- 落地**方案 1A**：跨 `vllm` 与 `llamacpp` 的端到端真实增量 SSE 流式输出、客户端断连取消、超时控制及受控并发槽位调度。
- 保持既有 SQLite 数据库、API 路径与鉴权、CLI 及 `vllm` / `SentenceTransformers` 端点的 100% 向后兼容。
- 全部质量门禁（`ruff`、`ty`、`tach`、`pytest`、前端构建）零错误通过，并在更新后的本机部署环境完成 `tencent/Hy-MT3-7B-GGUF` 真实 Colab T4 验收与指标记录。

**Non-Goals：**
- 不另起一套独立的调度器或绕过 `ControlPlaneServices` / `EndpointManager`。
- 不在 Colab VM 暴露公网入站端口或引入第三方穿透隧道；控制面与 Colab 之间仍严格通过 `google-colab-cli` 回环通道交互。
- 本次变更不扩展 `/chat/completions` 多模态图片/音频入参推理（但探测层需正确识别并分离 `mmproj` 视觉投影文件，避免误算入纯文本主权重）。
- 未经过真实 T4 实测的模型或量化版本，绝不标记为「已实测（`verified`）」。

## Decisions

### 决策 1：模块化 HF/GGUF 探测与有界二进制头 Range 解析
- **方案**：新建独立模块 `src/gpu_boats/gguf_probe.py`（在 `tach.toml` 中登记，仅依赖 `gpu_boats.models`，供 `estimator.py` 调用）：
  1. 并发请求 `https://huggingface.co/api/models/{id}?blobs=true`（并在存在子目录文件或缺少 LFS 信息时请求 `/api/models/{id}/tree/{rev}?recursive=true`）以及 `/{id}/raw/{rev}/config.json`（严格保持同源 `<=3` 跳重定向保护）。
  2. 仓库文件分类与分片聚合：
     - 识别仓库内全部格式：`gguf`、`safetensors`、`pytorch_bin`、`awq`、`gptq`、`fp8`、`diffusers`。
     - 正则解析 GGUF 量化标识（`Q2_K`、`Q3_K_S/M/L`、`Q4_0`、`Q4_K_S/M`、`Q5_0`、`Q5_K_S/M`、`Q6_K`、`Q8_0`、`IQ1_*`、`IQ2_*`、`IQ3_*`、`IQ4_*`、`F16`/`BF16`/`FP16`/`F32`/`MXFP4` 等）以及分片命名（`*-00001-of-0000N.gguf`）。
     - 将分片 GGUF 聚合为单个逻辑量化变体：总大小 = 全部分片字节之和，记录分片列表、分片数与入口首片路径，并校验 `1..N` 分片完整性（缺片直接给出确定性硬拦截）。
     - 自动区分主模型权重与辅助文件（`mmproj`、`imatrix`、`draft`、`projector`、`lora`/`adapter` 及非权重资产）。
  3. 对当前选中（或默认推荐）的主 GGUF 首片发起有界 `Range: bytes=0-65535` 请求（上限 128 KiB，超时 4s，仅允许跳转至 `huggingface.co` 及官方只读 CDN `*.hf.co`，强制 HTTPS 与 TLS 证书校验），使用纯 Python `struct` 解析 GGUF v2/v3 二进制头 KV 表（零新增第三方依赖），精准提取：
     - `general.architecture`、`general.type`、`general.file_type`
     - `<arch>.block_count`（层数）、`<arch>.context_length`、`<arch>.embedding_length`、`<arch>.attention.head_count`、`<arch>.attention.head_count_kv`、`<arch>.attention.key_length`、`<arch>.attention.value_length`
     - `tokenizer.chat_template` / `tokenizer.ggml.model`
  4. 若 Range 读取超时或被截断，则回退合并 HF API 顶层 `gguf` 摘要对象（`total`、`architecture`、`context_length`、`chat_template`），并将缺失精确架构维度标为非确定性风险提示而非假通过。
- **备选方案与权衡**：
  - *仅依赖 HF `/api/models/{id}` 顶层 `gguf` 字段*：缺少 `block_count`、`head_count_kv` 与 `key_length`，无法精确计算 T4 15 GiB 下的 KV Cache；故放弃。
  - *引入 `gguf` 第三方 Python 包*：增加依赖面，而纯 Python 解析 GGUF v2/v3 头仅 ~120 行且可严格控制内存与字节上界；故选用纯 Python 实现。

### 决策 2：分后端显存账本、三级风控分层与 T4 四档动态推荐
- **方案**：在 `estimator.py` 重构 `preflight_endpoint_model()`，输出结构化 `VramBreakdown`：
  - `weights_total_gb`：GGUF 直接采用实际文件/分片字节总和（`bytes / 1024³`）；SafeTensors 采用 `safetensors.parameters` 按各 tensor dtype 精确累加；不再用 `params_b * 2.0` 覆盖真实量化文件大小。
  - `weights_gpu_gb`：`weights_total_gb × (gpu_layers / total_layers)`（`llamacpp` 默认 `n_gpu_layers=-1`/`999`，即 100% 全层驻留 GPU）。
  - `kv_cache_gb`：
    - `llamacpp`：`2 × gpu_layers × n_kv_heads × head_dim × ctx_len × parallel_slots × kv_bytes / 1024³`，其中 KV 精度字节数：`f16 = 2.0`、`q8_0 = 1.0625`、`q4_0 = 0.5625`。启动 `llama-server` 时传入 `--ctx-size <ctx_len * parallel_slots> --parallel <parallel_slots>`，保证用户配置的“上下文长度（如 4096/8192）”语义为**单请求槽位可用上下文**，与 vLLM `--max-model-len` 一致。
    - `vllm`：保留既有 `gpu_memory_utilization=0.88`、eager 开销与并发 KV 估算逻辑，确保老端点预检行为不退化。
  - `cuda_runtime_gb`：按后端区分 CUDA 上下文开销（`llama-server` 约 `0.55 GiB`、`vllm` eager 约 `1.50 GiB`、`SentenceTransformers` 约 `1.00 GiB`）。
  - `compute_buffer_gb`：依据 `batch_size`、隐藏维度与上下文动态估算计算图与激活缓冲（`llama.cpp` 约 `0.35–0.90 GiB`）。
  - `safety_margin_gb`：保留安全余量（T4 为 `0.50 GiB`，可用总显存 `15.0 GiB`）。
- **三级风控分层**：
  - `blockers`（**确定性不兼容，不可绕过**）：404 仓库不存在、`MODEL_GATED`、能力/格式不匹配（如 GGUF 强选 `vllm`、SafeTensors 强选 `llamacpp`、Diffusers/ASR/Embedding 选 `llm`）、`FAKE_QUANTIZATION`、T4 上非 GGUF 后端使用 `fp8`/`bf16`、`auto_map`（vLLM/ST 禁用 `trust_remote_code`）、分片缺失、明确不支持的架构、上下文超出原生上限、以及无法在目标 GPU 上运行的硬 OOM。
  - `risks`（**非确定性风险，允许显式试部署 `allow_risky_deploy=true`**）：剩余显存余量偏紧（`< 0.8 GiB`）、启用部分 CPU offload（`n_gpu_layers < total_layers`，明确提示吞吐下降）、未知/新增 GGUF 架构、Range 头读取不完整、HF Hub 临时不可达。
  - `verification_status`：严格区分 `verified`（已实测，仅来自真机 T4 实测通过后的白名单登记）、`theoretical`（理论兼容）、`risky`（试部署风险）与 `incompatible`（不兼容）。
- **T4 16GB 四档动态推荐（`t4_recommendations`）**：
  - 基于仓库实际可用的完整主 GGUF 文件与真实显存/KV 账本动态计算（不按固定参数量阈值硬切）：
    1. `speed`（极速优先）：显存占用最小且可全 GPU 加载的量化版本（优先较小量化如 `Q4_0`/`IQ3`/`Q3_K_M`/`IQ2`）。
    2. `balanced`（均衡优先）：优先 `Q4_K_M` / `Q5_K_M` / `IQ4_XS` 且在 T4 上可满足 `>=4096–8192` 上下文与充足安全余量。
    3. `quality`（质量优先）：在显存与上下文预算允许下优先选择 `Q8_0` / `Q6_K` / `Q5_K_M`。
    4. `extreme`（极限部署）：对全层+默认上下文会超 T4 显存的更大版本，动态给出降低上下文（如 `2048`）、并发槽位设为 `1`、KV 切换 `q8_0` 或计算可行的部分 CPU offload 层数，并明确标注性能下降提示。

### 决策 3：可解释智能推理后端路由（`engine="auto"`）
- **方案**：在 `estimator.py` 实现统一路由函数 `resolve_backend_routing()`，供预检、创建、更新与 Worker 启动共享：
  - `capability in ("embedding", "rerank")` → 沿用 `SentenceTransformers` 路径。
  - `capability == "llm"`：
    - 用户显式指定引擎时，强校验仓库格式与 GPU 兼容性，不兼容直接拦截。
    - `engine == "auto"` 时：
      - 仓库为纯 GGUF 或用户选定了 `.gguf` 文件 → `llamacpp`；
      - 多格式仓库同时含 SafeTensors 与 GGUF：若 SafeTensors/AWQ/GPTQ 在目标 GPU 兼容且不 OOM，优先推荐 `vllm`；若 SafeTensors 在 T4 会 OOM 或为 FP8/BF16 不兼容，而 GGUF 变体适配 T4，则自动推荐 `llamacpp`，并在前端展示多格式切换入口；
      - 纯 SafeTensors/AWQ/GPTQ → 经 GPU 架构与量化内核校验后路由 `vllm`（T4 拒绝原生 FP8 与 BF16）；
      - 全部分支均返回可读的 `resolved_engine` 与 `routing_reason`。

### 决策 4：CUDA `llama-server` Worker 实现与生命周期复用
- **方案**：在 `src/gpu_boats/endpoints.py` 的 `_build_remote_worker_script()` 中以模块化辅助函数接入 `ENGINE == 'llamacpp'` 分支，自动复用 `EndpointManager` 的全部生命周期能力：
  1. **CUDA / GPU 检测**：调用 `nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader`（辅以 `torch.cuda` 兜底）识别 SM 架构（T4=7.5，L4=8.9，A100=8.0，H100=9.0 等）与驱动/CUDA 版本。
  2. **预编译优先 + 源码编译降级**：
     - 缓存路径：`BASE_DIR / '.cache/gpuboats/llama-cpp/<pinned_tag>'`。
     - 优先下载固定验证版本标签的官方 `ggml-org/llama.cpp` Linux x64 CUDA 预编译包，解压后立即校验 `llama-server --version` 与 `--list-devices` 是否可见 CUDA GPU；
     - 若预编译版本因 GLIBC / CUDA 运行时差异不可用，自动降级至固定 tag 浅克隆 + `cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=<sm> -DLLAMA_CURL=OFF` 编译 `llama-server`（编译期间每 15 秒打印心跳防止 `colab exec` 空闲超时）。
  3. **GGUF 下载、缓存与完整性校验**：
     - 使用 `huggingface_hub.hf_hub_download` 配合固定 `revision` 下载目标 `model_file` 及全部分片至 `/content/.cache/huggingface`（支持同 VM 复用缓存）。
     - 校验文件存在、前 4 字节为 `b'GGUF'` 魔数、字节数与预期一致（以及可用时的 LFS SHA256）。
  4. **启动与运行时管理**：
     - 仅绑定回环 `127.0.0.1:<PORT+1>`，`subprocess.Popen(..., start_new_session=True)`，无 `shell=True`。
     - 参数映射：`--model`、`--alias <MODEL_NAME>`、`--n-gpu-layers`（默认 `999` 全层 offload）、`--ctx-size <max_model_len * parallel_slots>`、`--parallel`、`--batch-size`、`--ubatch-size`、`--cache-type-k` / `--cache-type-v`、`--flash-attn`、`--jinja`（启用原生 chat template）、`--no-webui`、`--metrics`。
     - 轮询 `http://127.0.0.1:<PORT+1>/health` 等待就绪（200 为就绪，503 为加载中）；`/healthz` 检测子进程提前退出返回 503 触发 `EndpointManager` 熔断与自愈；收到 `SIGTERM`/`SIGINT`/超时时按进程组优雅停止并兜底 `SIGKILL`。
     - 启动失败时解析脱敏 stderr，识别 CUDA OOM、不支持的模型架构或量化类型并附带可执行降级建议。

### 决策 5：方案 1A — 端到端真流式 SSE、请求取消与凭证锁粒度优化
- **方案**：
  1. **基于 `colab exec` Stdout 帧协议的真流式透传**：
     - 在 `providers/_exec.py` 新增流式行读取执行器 `stream_sanitized_subprocess(...)`，支持对推理 stdout 关闭磁盘落盘（`log_to_disk=False`，严防用户 prompt/回复写入本地日志文件）并支持 `cancel_event` 实时按进程组终止子进程。
     - 在 `ComputeProvider`（`base.py`、`colab.py`、`mock.py`）新增 `execute_script_stream(...)`。
     - 远端回环 Worker（`gpuboats_ep_worker.py`）的 `POST /chat/completions` 支持 `"stream": true`，向底层 `vllm` 或 `llama-server` 透传 `stream=true` 与 `stream_options={"include_usage": true}` 并逐行回传 SSE。
     - 控制面下发的 `call_stream.py` 以 `python -u` 无缓冲逐行输出 `GPUBOATS_SSE:<json>` / `GPUBOATS_DONE` / `GPUBOATS_ERR:<json>`；FastAPI `StreamingResponse` 消费 `EndpointManager.invoke_chat_stream(...)`，监听 `request.is_disconnected()` 立即置位 `cancel_event` 中止远端生成并释放 in-flight 租约。
  2. **细化 `CredentialVault` 单账号锁粒度实现并发推理**：
     - 新增 `CredentialVault.isolated_readonly_env(account_id)` 供推理类 `colab exec`/`upload`/`download` 使用：仅在解密 keyring 与复制 `sessions.json` 到独立随机 tmpfs 目录的毫秒级窗口持有账号锁，随后立即释放锁并发执行 `colab` 子进程；退出时安全擦除 tmpfs（若检测到 `colab` 刷新了 OAuth token 文件，则短时重获锁原子回写密文）。`colab new`/`stop`/`whoami` 等状态变更命令仍保持完整串行锁。
     - 在 `EndpointManager` 内维护每端点 `asyncio.Semaphore`（上限取自引擎 `parallel_slots` / 配置值），超限时返回结构化 429/503 背压而非压垮 T4 显存。

### 决策 6：向后兼容的数据模型（SQLite v4）与前端交互
- **数据库 v4 迁移（`storage.py`）**：沿用既有事务重建表模式，将 `model_endpoints.engine` 约束扩展为 `('auto','vllm','llamacpp','strata','magnitude')`，新增可空列 `model_file TEXT` 与 `engine_config_json TEXT`；既有 vLLM / SentenceTransformers 行零改动平滑升级。
- **配置模型（`models.py`）**：新增 `LlamaCppEngineConfig`（`n_gpu_layers`、默认 `-1`；`parallel_slots` 默认 `2`；`batch_size` 默认 `512`；`ubatch_size` 默认 `256`；`kv_cache_type: Literal["f16","q8_0","q4_0"]` 默认 `"f16"`；`flash_attn: bool = True`），校验严格边界并在 `CreateEndpointRequest` / `UpdateEndpointRequest` / `ModelEndpointRecord` / `EndpointPreflight*` 中以可选字段暴露，保持旧客户端完全兼容。
- **前端面板（`EndpointsView.tsx`）**：
  - 完整保留四行一句话新建端点的视觉风格与交互习惯；
  - 探测到 GGUF 仓库时，在预检卡片内展开「GGUF 量化版本与 T4 推荐策略」选择区，展示每个量化文件的实际大小、预计显存与剩余显存、建议上下文、验证状态徽章（`已实测` / `理论兼容` / `试部署风险` / `不兼容`）与「一键应用推荐参数」按钮；
  - 高级参数面板根据当前解析引擎动态切换：`llamacpp` 仅展示 GGUF 文件、GPU Offload 层数、上下文长度、并发槽位、Batch Size、KV Cache 精度与 Revision；`vllm` 仅展示 vLLM 精度/上下文参数；
  - 仅存在非确定性 `risks` 时，提供「我已知晓风险并试部署」勾选开关，勾选后可创建；存在确定性 `blockers` 时始终禁用提交。

## Risks / Trade-offs

- **[预编译 `llama-server` 与 Colab Ubuntu/CUDA 版本不兼容]** → 解压后立即执行 `--list-devices` 校验 CUDA 设备可见性；锁定实测可用的 `ggml-org/llama.cpp` release tag；校验失败自动降级为指定 `CMAKE_CUDA_ARCHITECTURES` 的源码编译并输出 15s 心跳，避免超时。
- **[并发 `colab exec` 下 OAuth Token 刷新竞争]** → 每次并发调用使用独立 tmpfs 副本，退出时仅在 token 文件 mtime/哈希变更时短时加锁合并回写；创建/停止/认证类命令保持独占锁。
- **[`colab exec` 标准输出缓冲导致流式延迟]** → 远端流式代理使用 `python -u` + 逐帧 `flush=True`，控制面按行异步消费 `proc.stdout`。
- **[推理内容意外写入控制面磁盘日志]** → 推理流式 stdout 通道强制 `log_to_disk=False`，仅脱敏后的错误与生命周期事件允许落盘。
- **[大型 GGUF 下载与冷启动耗时较长]** → 复用 Colab 本地 `/content/.cache/huggingface`，下载与编译阶段每 15 秒输出心跳，并在需要源码编译时放宽启动超时阈值。
- **[T4 SM 7.5 上 `flash-attn` 与量化 KV Cache 兼容性]** → 默认 KV 精度设为稳妥的 `f16`，在真实 T4 验收中实测 `flash-attn` 与 `q8_0`/`q4_0` KV 组合，若特定版本存在限制则自动回退并在文档明确说明。

## Migration Plan

1. 完成后端与前端编码，运行全部静态检查与自动化测试（`ruff`、`ty`、`tach check`、`pytest`、`npm run build`）至 0 错误。
2. 通过 `docker compose up -d --build gpu-boats` 更新本机已部署的 `gpu-boats` 容器（保留 `gpu_boats_data` 数据卷与已有算力平台账号），启动时自动执行幂等 SQLite v4 迁移。
3. 验证 `/healthz`、既有账号与端点完整性，并通过 Kettu 浏览器验证前端页面交互。
4. 在本机已登录 Colab 账号的真实 T4 环境中，针对 `tencent/Hy-MT3-7B-GGUF` 执行完整验收测试（Q4_K_M、Q8_0、4096/8192 上下文、中日英互译、流式与非流式、常驻与休眠、异常退出恢复、CU 预算停止、OOM 处理及 vLLM/SentenceTransformers 回归），记录真实性能与 CU 数据。
5. 仅将真实 T4 验收通过的配置写入 `verified` 登记表，并交付变更说明、验收指标报告与使用文档。
6. **回滚方案**：由于数据库 v4 迁移均为向后兼容的增广/可空列变更，回滚只需休眠 `llamacpp` 端点并切回上一版容器镜像即可。

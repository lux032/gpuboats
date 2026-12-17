# GGUF 模型部署与 CUDA `llama.cpp` 后端使用指南及 T4 实测验收报告

本文档面向 **GPU.Boats** 运维与开发者，完整说明多推理后端架构升级（`vLLM` + `llama.cpp` + `SentenceTransformers`）的使用方式、显存预检与 T4 调优策略、CLI/API 示例、真实 Colab Tesla T4（16GB）全量实测数据、变更摘要，以及尚未验证项与已知限制。

---

## 1. 多推理后端路由总览

用户只需输入任意 Hugging Face 模型 ID（保持 `engine="auto"`），控制平面即可自动探测仓库文件列表、LFS 精确字节大小、量化配置与 GGUF 二进制头元数据，并输出可解释的路由理由（`routing_reason`）：

| 模型能力 / 权重格式 | `auto` 自动路由后端 | 说明与硬件拦截 |
| :--- | :--- | :--- |
| LLM · GGUF（纯 GGUF 或 SafeTensors 超显存的多格式仓库） | **`llamacpp`**（CUDA `llama-server`） | 自动解析量化类型（`Q4_K_M`/`Q5_K_M`/`Q6_K`/`Q8_0`/`IQ*` 等）、聚合分片、分离 `mmproj`/`imatrix` 辅助文件并固定不可变 SHA |
| LLM · SafeTensors / AWQ / GPTQ | **`vllm`** | 自动拦截 NVIDIA T4（SM 7.5）不支持的原生 `BF16` / `FP8` 与假量化参数 |
| Embedding / Reranker | **`SentenceTransformers`** | 完整保留既有向量化与重排能力，禁止错误套用 `vllm`/`llamacpp` |

---

## 2. 显存预检机制与 T4 16GB 四档推荐策略

系统已彻底移除「参数量 × 固定 FP16」的粗略估算，对 `llamacpp` 端点按以下分项账本（`vram_breakdown`）精确计算：

- **GPU 权重占用（`weights_gpu_gb`）**：按实际 GGUF 权重（含分片总和）字节数 × GPU 卸载层数比例计算；
- **KV Cache 占用（`kv_cache_gb`）**：通过有界 HTTP Range（前 64 KiB，仅允许 `https://huggingface.co` / `*.hf.co`）解析 GGUF v2/v3 二进制头的层数、KV 头数与 K/V 头维度，并结合 `max_model_len`（单槽位上下文）、`parallel_slots` 与 `kv_cache_type`（`f16` / `q8_0` / `q4_0`）计算；
- **CUDA 运行时与计算缓冲（`cuda_runtime_gb` + `compute_buffer_gb` + `safety_margin_gb`）**：计入 `llama-server` CUDA 上下文、批处理计算缓冲与 T4 安全余量。

### 三级兼容性门禁

1. **确定性硬拦截（`blockers` / `incompatible`）**：如格式不匹配（`CAPABILITY_MODEL_MISMATCH`）、分片缺失（`INCOMPLETE_GGUF_SHARDS`）、超过 64 分片上限、确定性超显存（`OOM`，附可执行调优建议 `oom_suggestions`）等——**即使传入 `allow_risky_deploy=true` 也不可绕过**。
2. **非确定性试部署风险（`risks` / `risky`）**：如未知 GGUF 架构、元信息不完整、部分 CPU 卸载（`PARTIAL_CPU_OFFLOAD`）、紧余量（`< 0.8 GiB`）或离网未校验部署——需显式勾选/传入 `allow_risky_deploy=true` 方可创建。
3. **验证状态分离（`verification_status`）**：严格区分 `verified`（已实测，绑定模型 + 文件 + 引擎 + 不可变 revision）、`theoretical`（理论兼容）、`risky`（试部署风险）与 `incompatible`（不兼容）；未经过真实 GPU 验证的量化文件不会标记为 `verified`。

### T4 16GB 动态四档推荐

| 档位（`tier`） | 策略逻辑 | 典型适用场景 |
| :--- | :--- | :--- |
| **极速优先（`speed`）** | 满足全层 GPU 卸载的最小体积量化文件 + `ctx=4096` | 追求最快冷启动下载与最高解码速度 |
| **均衡优先（`balanced`）** | 优先选择 `Q4_K_M` / `Q5_K_M` 且保留充足剩余显存与 `8192` ctx | 默认主力：质量、并发与显存余量平衡 |
| **质量优先（`quality`）** | 显存与上下文预算允许时优先 `Q6_K` / `Q8_0` 全层 GPU 卸载 | 高精度多语种翻译与专业文本处理 |
| **极限部署（`extreme`）** | 针对超大模型，自动建议降上下文、`parallel_slots=1`、`q8_0/q4_0` KV 或部分 CPU offload | 明确提示解码性能下降，需用户确认试部署 |

---

## 3. 快速上手：Web 控制台、REST API 与 CLI 示例

### 3.1 Web 控制台（一句话部署）

1. 打开「模型端点」→ 在顶部 Hugging Face 输入框填写仓库 ID（例如 `tencent/Hy-MT3-7B-GGUF`）。
2. 预检卡片自动识别 `GGUF` 并路由至 `llamacpp`，展示可选量化文件卡片、实际大小、分项显存账本与 T4 推荐策略按钮。
3. 点击目标量化文件或「一键应用推荐参数」；如需微调 `-ngl`、`parallel_slots`、`batch_size`、`ubatch_size`、`kv_cache_type`、`flash_attn` 或固定 revision，展开「查看/微调高级引擎参数」即可（系统会自动隐藏 vLLM 专属量化选项）。

### 3.2 REST API 示例

#### 1) 实时模型预检
```bash
curl -X POST "http://127.0.0.1:8000/api/v1/endpoints/preflight" \
  -H "Authorization: Bearer $GPU_BOATS_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model_name": "tencent/Hy-MT3-7B-GGUF",
    "capability": "llm",
    "accelerator": "T4",
    "engine": "auto",
    "fetch_hf": true
  }'
```

#### 2) 创建 `llama.cpp` GGUF 端点（常驻或按需休眠）
```bash
curl -X POST "http://127.0.0.1:8000/api/v1/endpoints" \
  -H "Authorization: Bearer $GPU_BOATS_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "id": "ep-hy-mt3-7b-q4",
    "name": "Hy-MT3-7B Q4_K_M (T4)",
    "capability": "llm",
    "engine": "auto",
    "account_id": "5x",
    "model_name": "tencent/Hy-MT3-7B-GGUF",
    "model_file": "Hy-MT3-7B-Q4_K_M.gguf",
    "accelerator": "T4",
    "lifecycle_mode": "always_on",
    "max_daily_cu": 50.0,
    "max_model_len": 8192,
    "engine_config": {
      "n_gpu_layers": -1,
      "parallel_slots": 2,
      "batch_size": 512,
      "ubatch_size": 256,
      "kv_cache_type": "f16",
      "flash_attn": true
    }
  }'
```

#### 3) OpenAI 兼容真增量 SSE 流式调用（上层完全无感底层为 `vllm` 还是 `llamacpp`）
```bash
curl -N -X POST "http://127.0.0.1:8000/api/v1/endpoints/ep-hy-mt3-7b-q4/chat/completions" \
  -H "Authorization: Bearer $GPU_BOATS_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "tencent/Hy-MT3-7B-GGUF",
    "messages": [{"role": "user", "content": "请将这句话翻译成英文：推理平台现已支持 GGUF。"}],
    "max_tokens": 128,
    "stream": true
  }'
```

### 3.3 CLI 示例

```bash
gpu-boats endpoints create ep-hy-mt3-7b-q4 \
  --name "Hy-MT3-7B Q4_K_M" \
  --account 5x \
  --model tencent/Hy-MT3-7B-GGUF \
  --model-file Hy-MT3-7B-Q4_K_M.gguf \
  --engine auto \
  --accelerator T4 \
  --max-model-len 8192 \
  --n-gpu-layers -1 \
  --parallel-slots 2 \
  --kv-cache-type f16 \
  --lifecycle-mode always_on \
  --max-daily-cu 50.0
```

---

## 4. 真实 Colab T4 验收测试报告（2026-12-17）

### 4.1 实测环境
- **宿主机部署**：本机 Docker 容器 `gpu-boats`（Granian 单写模式 + SQLite v4 迁移 + 持久化卷 `gpu_boats_data`）
- **远端算力**：Google Colab 账号 `5x`，**NVIDIA Tesla T4 16GB（15,360 MiB / SM 7.5）**，Ubuntu 24.04.5 LTS，NVIDIA Driver `580.82.07`，系统 CUDA `13.0`
- **推理引擎**：官方预编译 `llama.cpp b13409`（CUDA 12.8 + 自动挂载 `cudart-12.8` 共享库）
- **重点目标仓库**：`tencent/Hy-MT3-7B-GGUF`（固定不可变 revision `4447cb3fa166b0a9b7219fe942a7fa979ac46423`，架构 `hunyuan-dense`，32 层，8 KV 头，原生上下文 `262144`）

### 4.2 实测性能与显存汇总表

| 测试配置 | 冷启动总耗时 | 分项耗时（二进制 / 下载校验 / 模型加载） | 实测显存（`nvidia-smi`） | 预检预测显存 | SSE TTFT（稳态） | 解码速度（tokens/s） | 2 路并发墙钟耗时 | 结果 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Hy-MT3-7B-Q4_K_M.gguf`（8192 ctx × 2）** | `192.62s` | `25.66s` / `57.55s` / `99.13s` | **`7,131 / 15,360 MiB`**（`6.96 GiB`） | `7.96 GiB`（含余量） | `2.652s`（96 分片） | **`30.34 tok/s`** | `4.662s`（单路 `4.66s`/`4.14s`） | **PASS（已登记 `verified`）** |
| **`Hy-MT3-7B-Q4_K_M.gguf`（4096 ctx × 2）** | `204.43s` | `25.61s` / `61.32s` / `106.63s` | **`6,105 / 15,360 MiB`**（`5.96 GiB`） | `6.92 GiB`（含余量） | 首请求含冷热身 | **`35.32 tok/s`** | — | **PASS（已登记 `verified`）** |
| **`Hy-MT3-7B-Q8_0.gguf`（8192 ctx × 2）** | `307.70s` | `27.12s` / `107.78s` / `162.18s` | **`10,547 / 15,360 MiB`**（`10.30 GiB`） | `11.30 GiB`（含余量） | `2.700s`（45 分片） | **`24.99 tok/s`** | `3.783s`（单路 `3.78s`/`3.38s`） | **PASS（已登记 `verified`）** |
| **回归：`vLLM` `tencent/Hy-MT3-1.8B`（FP16, 4096）** | `397.14s` | — | `12,641 / 15,360 MiB` | — | `3.141s`（14 分片） | `18.36 tok/s` | — | **PASS** |
| **回归：`SentenceTransformers` `BAAI/bge-m3`** | `83.71s` | — | `1,195 / 15,360 MiB` | — | 非流式 `/embeddings` | `dim=1024`, 中英余弦 `0.8754` | — | **PASS** |

> **关键发现**：`Q4_K_M` 从 `8192 ctx` 降至 `4096 ctx` 后，真实 `nvidia-smi` 显存从 `7,131 MiB` 精确降至 `6,105 MiB`（差值 **`1,026 MiB = 1.00 GiB`**），与 GGUF 头推导公式（`128 KiB/token × 4096 × 2 slots = 1.00 GiB`）完全一致。

### 4.3 功能与生命周期专项验收结果

| 验收项目 | 实测结果 | 证据摘要 |
| :--- | :---: | :--- |
| 中↔英 / 中↔日多语种翻译 | **PASS** | `Q4_K_M`（4 组）与 `Q8_0`（3 组）全部 `HTTP 200`，译文自然准确，完整返回 `prompt_tokens` / `completion_tokens` / `total_tokens` |
| 真增量 SSE 流式与非流式 API | **PASS** | `Q4_K_M` 输出 96 个增量分片、`Q8_0` 输出 45 个增量分片、`vLLM` 输出 14 个增量分片；无伪造合并 |
| 常驻运行与按需休眠 | **PASS** | `always_on` 保活正常；`POST /sleep` 后转为 `sleeping` 且 `usage/sync` 确认 `active_assignments=0`（0 CU） |
| 连续稳定性 | **PASS** | `Q4_K_M` 连续 6/6 次请求全部 `200 OK`，单次均值 `6.314s`（方差极小） |
| Worker 异常退出恢复 | **PASS** | 对远端 `llama-server` + Worker 执行 `SIGKILL` 后，探测请求立即返回 `502` 并记录 `health_failures=1`；重建恢复耗时 `176.37s`（新实例 `epoch 1 → 2`），恢复后翻译返回 `200 OK` |
| CU 预算耗尽正确停止 | **PASS** | 端点累计 `0.2760 CU` 时将 `max_daily_cu` 调降至 `0.138 CU`，控制平面立刻停止远端 T4 并转为 `state=sleeping`、`pause_reason=daily_budget`、`keep_warm_active=false`、`active_assignments=0` |
| 显存不足与不兼容拦截 | **PASS** | 强制 `vllm` 部署 GGUF 返回 `422 CAPABILITY_MODEL_MISMATCH`（带 `allow_risky_deploy=true` 仍不可绕过）；`Q8_0` 32K×4 返回 `422 OOM` 与调优建议；冷启动超时回滚自动终止 Colab 实例（`Session terminated`） |
| 真实总 CU 消耗与零残留核查 | **PASS** | 含首次预编译诊断、全部 GGUF 测试与双后端回归在内，账号 `5x` 余额由 `912.77 CU` → `911.80 CU`，**总实耗 `0.97 CU`**；验收结束 `active_assignments=0`、`usage_rate_per_hr=0.0` |

---

## 5. 代码变更与独立 Review 摘要

### 核心变更模块
- **GGUF 探测与显存/路由重构**：新增 [gguf_probe.py](file:///home/ubuntu/ds-workspace/gpuboats/src/gpu_boats/gguf_probe.py)，升级 [estimator.py](file:///home/ubuntu/ds-workspace/gpuboats/src/gpu_boats/estimator.py)、[models.py](file:///home/ubuntu/ds-workspace/gpuboats/src/gpu_boats/models.py) 与 [tach.toml](file:///home/ubuntu/ds-workspace/gpuboats/tach.toml)。
- **SQLite v4 幂等迁移与服务编排**：升级 [storage.py](file:///home/ubuntu/ds-workspace/gpuboats/src/gpu_boats/storage.py)、[services.py](file:///home/ubuntu/ds-workspace/gpuboats/src/gpu_boats/services.py) 与 [cli.py](file:///home/ubuntu/ds-workspace/gpuboats/src/gpu_boats/cli.py)。
- **CUDA `llama.cpp` Worker 与真流式 SSE / 并发槽位（方案 1A）**：升级 [endpoints.py](file:///home/ubuntu/ds-workspace/gpuboats/src/gpu_boats/endpoints.py)、[api.py](file:///home/ubuntu/ds-workspace/gpuboats/src/gpu_boats/api.py)、[security.py](file:///home/ubuntu/ds-workspace/gpuboats/src/gpu_boats/security.py)、[providers/_exec.py](file:///home/ubuntu/ds-workspace/gpuboats/src/gpu_boats/providers/_exec.py)、[providers/colab.py](file:///home/ubuntu/ds-workspace/gpuboats/src/gpu_boats/providers/colab.py) 与 [providers/mock.py](file:///home/ubuntu/ds-workspace/gpuboats/src/gpu_boats/providers/mock.py)。
- **前端控制台升级**：升级 [web/src/lib/api.ts](file:///home/ubuntu/ds-workspace/gpuboats/web/src/lib/api.ts)、[web/src/lib/i18n.ts](file:///home/ubuntu/ds-workspace/gpuboats/web/src/lib/i18n.ts)、[web/src/components/QuickStartView.tsx](file:///home/ubuntu/ds-workspace/gpuboats/web/src/components/QuickStartView.tsx) 与 [web/src/components/EndpointsView.tsx](file:///home/ubuntu/ds-workspace/gpuboats/web/src/components/EndpointsView.tsx)。
- **独立第二模型审查（Codex CLI `gpt-6.3-astra` 标准模式）**：完成全量 diff + OpenSpec 规范审查，确认并修复全部 15 项 P1 与 18 项 P2 问题，补齐专项回归单测，最终质量门禁 `ruff` / `ty` / `tach` / `168/168 pytest` / `tsc -b && vite build` 均 0 错误通过。

---

## 6. 尚未验证项与已知限制（如实披露）

1. **尚未真实上卡验证的组合**：
   - `tencent/Hy-MT3-7B-GGUF` 的 **`Hy-MT3-7B-IQ2.gguf`** 本次未实测，因此其在预检白名单中严格保持 **`theoretical`（理论兼容）**，未标记为「已实测」。
   - **多分片 GGUF（`*-00001-of-0000N.gguf`）** 与 **多模态 `mmproj` 视觉推理** 的分片聚合、每分片校验与辅助文件隔离均已通过自动化单测，但尚未在真实 T4 上执行大型多片 GGUF 拉取测试（当前版本不将 `mmproj` 自动挂载为视觉编码器）。
   - **L4 / G4 / A100 / H100** 的非 T4 显卡以及 **多小时连续常驻稳定性**（超过 Colab 单次会话时长并经历多次后台定时保活与自动自愈周期）尚未开展超长时压测。
2. **冷启动首次请求热身延迟**：
   - 实测发现 `llama-server` 刚通过 `/health` 后的**第 1 次**推理请求存在约 `46s–85s` 的首次 CUDA kernel/页表热身延迟；自第 2 次请求起即稳定进入正常延迟（SSE TTFT `~2.65s–2.70s`，解码 `25–35 tok/s`）。
3. **Colab 平台固有特性**：
   - 每次单次请求经过 `colab exec` 隧道存在约 `~1.5s–2.5s` 的固有往返开销（已计入实测 TTFT）。
   - 若远端 Colab 实例在控制平面不知情的情况下被平台强行销毁，控制平面遵循 fail-closed 原则在检测到会话丢失时可能暂时冻结账号以防孤儿计费，可在核查 0 活跃实例后通过「核查并解冻」一键恢复。

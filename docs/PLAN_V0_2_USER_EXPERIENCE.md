# Colab.casa v0.2.0（第一期）开发计划：小白友好体验与开箱即用模型配方

> **状态**：规划与调研完成，待确认关键决策后启动实施  
> **目标**：让购买了 Google AI Pro / Ultra 订阅的普通 AI 用户（小白），无需懂 Docker、CUDA 或显存换算，即可在 3 分钟内安全、合规、零浪费地利用 Colab CU 跑通 Embedding、Rerank、开源小/中参数大模型批量推理/评测、OCR 与语音转写。

---

## 一、调研关键结论（2026-12 实测与官方文档核查）

1. **零下载精准显存估算（Hugging Face Hub API + `safetensors`）**：
   - 通过 `https://huggingface.co/api/models/{repo_id}` 与 `config.json`（及必要时 8 字节 HTTP `Range` 请求读取 `safetensors` Header）即可获取 `total_params` 与 GQA 注意力参数（`num_hidden_layers`、`num_key_value_heads`、`head_dim`），无需下载数 GB 权重文件。
   - **显存估算公式**：
     $$\text{VRAM} \approx \text{Weights} + \text{KV Cache} + \text{CUDA Context (1.2 GB)} + 20\% \text{ Safety Buffer}$$
   - **安全与离线兜底**：外网仅允许 `https://huggingface.co` 白名单（防 SSRF）；内置热门模型预置目录与手动参数量估算，无外网或离线环境依然 100% 可用。
2. **Colab GPU 硬件架构约束与 CU 费率参考**：
   - **T4（16 GB, Turing SM 7.5）**：~1.5–2.0 CU/hr；**不支持原生 FP8 Tensor Core**，必须引导使用 **AWQ 4-bit / GGUF Q4** 或小参数 FP16（Embedding / Rerank / Whisper）。
   - **L4（24 GB, Ada SM 8.9）**：~3.0–4.8 CU/hr；原生支持 **FP8** 与 AWQ 4-bit，是 7B–14B 与量化 32B/35B 模型的高性价比主力。
   - **A100（40/80 GB, ~10–15 CU/hr） / G4（96 GB, ~9–11 CU/hr） / H100（80 GB, ~18–22 CU/hr）**：大参数模型与高吞吐批处理。
   - *注：CU 费率为估算值，UI 必须明确标注“估算值，以 Google Colab 实际实时扣费为准”。*
3. **离线大模型批量推理（`vLLM` Offline `LLM.generate`）**：
   - 使用 `vLLM` 离线批处理 API（`LLM.generate(prompts, SamplingParams)`），**严禁在 Colab 上启动常驻 OpenAI HTTP API 服务**，严格遵守 Google Colab TOS，跑完导出 JSONL 立即释放 GPU。
4. **零 Docker 单命令启动（`uvx colab-casa up`）**：
   - 通过 `hatchling` 将 `web/dist` 与 `templates/` 打包进 wheel，经 `importlib.resources` 解析静态资源，单命令即可拉起本地单写 `Granian`（`--workers 1`）并自动打开浏览器进入引导页。

---

## 二、第一期（v0.2.0）四大核心模块设计

### 模块 1：模型显存 & CU 体检器（`src/colab_casa/estimator.py`）
- **核心能力**：
  - 内置热门模型预置清单（`BAAI/bge-m3`、`Qwen/Qwen3-Embedding-0.6B`、`BAAI/bge-reranker-v2-m3`、`faster-whisper-large-v3-turbo`、`Qwen` 小/中参数开源模型及用户自定义 HF Model ID）。
  - 支持两种输入模式：① 选预置模型 / 输入 HF Model ID（仅允许 `https://huggingface.co` 白名单查询）；② 手动输入参数量（如 `35B`）+ 量化方式（`fp16` / `bf16` / `fp8` / `awq-4bit` / `q4`）+ 上下文长度 + 样本条数。
  - 输出结构化体检结果：
    - 预计权重显存 + KV Cache + 安全余量总显存（GB）；
    - 各 GPU（`T4` / `L4` / `A100` / `G4` / `H100`）适配状态：`recommended` / `fits` / `incompatible_arch`（如 T4 + FP8）/ `oom`；
    - 预计耗时、预估 CU 消耗与“当前余额大约可跑几次”；
    - 若所选模型+精度装不下，自动给出降级建议（如“改用 `awq-4bit` 或切换 `L4`”）。
- **API & MCP 暴露**：
  - `POST /api/v1/estimator/check`（`jobs:read` 权限）
  - MCP Tool：`estimate_model_fit`（让 AI Harness 在提交任务前自动做显存与 CU 预检，绝不盲目选错卡）。

### 模块 2：开箱即用模型配方库（Recipes 扩展）
在现有 6 套模板基础上新增 2 套 LLM 模板并升级知识库模板：
1. **`templates/llm-batch-inference/`**（离线大模型批量推理）：
   - 基于 `vLLM` 离线 `LLM.generate`，支持 `quantization`（`auto` / `awq` / `fp8` / `none`）、`max_model_len`、`temperature`、`max_tokens`、`system_prompt`。
   - 输入 `prompts.jsonl`（`{"id": "...", "prompt": "..."}`），分批写出 `responses.jsonl` + `manifest.json`（含 tokens/sec 与峰值显存），强制 `trust_remote_code=False` + `signal.alarm` 硬超时。
2. **`templates/llm-eval-arena/`**（双模型横向对比评测）：
   - 上传同一批测试问题 `eval_prompts.jsonl`，依次加载两个候选模型（加载完模型 A 后 `destroy_model_parallel` + `torch.cuda.empty_cache()` 彻底清显存再加载模型 B），输出结构化 `eval_report.md` 与 `eval_results.jsonl`。
3. **升级 `embedding-batch`**：
   - 新增支持上传 `.md` / `.txt` 文本自动按字符切片（`chunk_size` / `chunk_overlap`）并输出标准向量包，方便小白直接导入本地 RAG / 向量库。
4. **配方元数据增强**：在 `template.yaml` 增加 `category`（`rag` / `llm` / `audio` / `document` / `benchmark`）、`difficulty`（`beginner` / `advanced`）和 `display_name_zh` / `display_name_en`。

### 模块 3：「3 步 A2UI 傻瓜向导」+ 自然语言托管
- **Web Console 新增「Simple / Expert」模式切换（小白默认进入 Simple Mode）**：
  - **Step 1 选配方**：按场景卡片选择（知识库向量化 / 跑开源 Qwen 批量处理 / 双模型对比 / 录音转字幕 / PDF OCR），内置显存 & CU 实时体检条（绿/黄/红一目了然）。
  - **Step 2 拖文件 & 设预算**：拖拽上传数据文件，滑块选择最大 CU 预算上限（自动拦截超预算与 OOM 卡型）。
  - **Step 3 一键启动 & 结果下载**：基于现有 **A2UI v1.0 Trusted Catalog** 弹出成本确认门控，执行中展示简洁进度与日志摘要，完成后直接提供一键下载成果包按钮。
- **自然语言托管（AI Harness 零门槛入口）**：
  - 更新 `skills/colab-casa-operator/SKILL.md` 与 `mcp_server.py`，加入 `estimate_model_fit` 强制前置流：用户在 Antigravity / Claude Code 里说一句自然语言，Harness 自动执行「显存体检 → 选最省钱 GPU → 预算校验 → 提交任务 → 轮询状态 → 拉取成果」。

### 模块 4：降低部署门槛（零 Docker 体验：`colab-casa up`）
- **打包静态资源与模板进 Wheel**：
  - 更新 `pyproject.toml`（`hatchling` force-include `web/dist` 与 `templates`），`app.py` 与 `config.py` 支持优先读取本地目录、回退读取包内嵌入资源（`importlib.resources`）。
- **新增 `colab-casa up` 单命令启动器**：
  - 自动检测并初始化 `~/.local/share/colab-casa`（`0700` 权限）；
  - 首次启动自动生成高熵本地 Admin API Key 并写入本机 `0600` 凭证文件（终端仅提示一次），**仅监听 `127.0.0.1:8000`**（安全默认不暴露公网）；
  - 自动拉起单写 `Granian --workers 1` 并在可选 `--open` 时打开本地浏览器；
  - 检测本机是否已安装 `google-colab-cli`，若未安装给出 1 行 `uv tool install` 安装命令或可视化 OAuth 授权引导向导。

---

## 三、分阶段实施与质量验收计划

1. **Step 1（核心引擎）**：实现 `src/colab_casa/estimator.py` + REST/MCP 接口 + 完整单测（含离线估算、T4 FP8 拦截、SSRF 白名单拦截）。
2. **Step 2（配方库）**：新增 `llm-batch-inference`、`llm-eval-arena`，升级 `embedding-batch` 切片支持与 `template.yaml` 元数据。
3. **Step 3（零 Docker 启动）**：实现 `colab-casa up` + 包内资源回退解析 + `colab-casa doctor` 环境自检命令。
4. **Step 4（A2UI 3 步向导前端）**：在 `web/` 实现 Simple Mode 3 步向导与实时显存/CU 体检卡片，走 Playwright 视觉与交互验收。
5. **Step 5（门禁、Codex 审查与发版）**：在 `VM 290` 跑通 5 项质量门禁 + 前端构建 + Codex 只读 Review + `qa-verify` 验收，发布 `v0.2.0`。

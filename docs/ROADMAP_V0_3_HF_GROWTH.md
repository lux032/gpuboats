# Colab.casa v0.3.0（第二期）备忘录：Hugging Face 生态与社区增长规划

> **状态**：已立项备忘（待第一期 `v0.2.0` 完成后启动）  
> **目标**：依托 Hugging Face 原生资产（Spaces / Datasets / Hub 集成 / Community Posts），为 `web-casa/colabcasa` 建立高频工具引流漏斗与可复现技术背书。

---

## 1. 免费高频刚需的 Hugging Face Space（核心引流载体）
- **组织账号**：注册 `huggingface.co/colab-casa`，绑定 GitHub `web-casa/colabcasa`。
- **Space 名称**：`Colab.casa — HF Model VRAM & Colab CU Calculator`（运行在免费 CPU Basic Space）。
- **核心功能**：
  1. 输入任意 Hugging Face Model ID，在线拉取 `api/models/{repo_id}` + `config.json` / `safetensors` Header，自动计算 FP16 / FP8 / Q4 显存需求。
  2. 结合 Colab GPU 规格（T4 16GB / L4 24GB / A100 40-80GB / G4 96GB / H100 80GB）与 SM 架构约束（如 T4 不支持原生 FP8），输出可运行卡型、预计 CU/小时、100 CU 可运行时长。
  3. 一键生成可直接复制运行的 `colab-casa` CLI 命令、Template YAML 与 MCP Prompt，并内置 Mock 模式 A2UI 控制台在线预览。

## 2. 公开的「每 CU 性价比榜单」（HF Dataset + Leaderboard）
- 使用 Colab.casa 的 `embedding-benchmark`、`llm-eval-arena`、`whisper-transcription` 等模板，在真实 Colab T4 / L4 上跑一批热门开源模型（BGE-M3、Qwen3-Embedding、Whisper large-v3-turbo、热门开源小/中参数 LLM）。
- 输出并开源 **Hugging Face Dataset**：包含吞吐率（docs/sec、tok/sec）、峰值显存（GB）、**每 1 CU 可处理量**，以及 100% 可复现的 `colab-casa` 模板命令与模型 commit revision。

## 3. 热门新模型“首日模板”借势策略
- 当 Qwen / DeepSeek / BGE / Mistral / Whisper 等发布热门开源小/中参数模型时，24 小时内完成：
  1. 在 `templates/` 补充或更新该模型的预置参数与量化推荐；
  2. 跑出 Colab T4/L4 实测显存与 CU 成本数据；
  3. 在对应 HF 模型页的 Community Discussion 分享可复现的实测数据与一键运行方式（坚持真实技术价值，不发硬广）。

## 4. 产品内 2 个 Hugging Face 原生钩子
1. **HF Model Hub 在线检索与自动锁 Revision**：在 Web UI 模板配置与显存体检器中直接搜索 HF Hub 模型，自动填入 `model_name` 与当前 commit `model_revision`（同时默认保持 `trust_remote_code=False` 安全红线）。
2. **成果一键回传 Hugging Face Dataset Repo**：支持将批处理产物（Embedding Parquet/JSONL、OCR Markdown、Whisper 字幕、LLM 批量推理结果）通过加密存放在 Vault 的 `HF_TOKEN` 直接推送到用户自己的 HF Dataset 仓库。

## 5. 社区内容分发
- 在 Hugging Face Community Blog / Posts 发布 2 篇英文实战长文（同步分发至 Show HN、Reddit `r/LocalLLaMA`）：
  - *Stop Wasting Your Google AI Pro/Ultra Colab CU: Turning Colab into an MCP-Controlled Batch GPU Engine*
  - *How Many Embeddings & Tokens Can 1 Colab Compute Unit Buy? Reproducible Benchmarks Across T4 & L4*

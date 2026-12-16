---
title: "03. 快速开始：3 步跑通 66 款开源模型"
description: "按场景与卡型挑选 66 款开源模型（含 6 款实时多模态交互模型）、使用显存体检与 15 分钟 CU 预估及下载 SHA-256 产物。"
lang: "zh"
slugKey: "quick-start"
chapter: "03"
updated: "2026-12-16"
---

# 03. 快速开始：3 步跑通 66 款开源模型

**「快速开始」** 专为希望“选好模型就能直接跑、跑完自动归零不浪费额度”的用户设计。你无需手写 Dockerfile 或配置 CUDA 驱动，只需 3 步即可完成从选型、显存体检到拿结果的全流程。

---

## 第 1 步：按场景或卡型挑选开源模型

控制台首页默认展示全部 **66 款** 精选开源模型（涵盖通用推理/Agent、多模态向量检索、专业翻译、OCR 文档解析、实时多模态交互、设计生图、语音转写与音视频生成 8 大场景），也可一键切换为 **15 套底层任务模板（场景）** 视图。

- **按用途筛选**：点击顶部分类胶囊（如 `通用 Agent 23`、`向量精排 7`、`翻译 2`、`OCR 视觉 6`、`实时多模态 6`、`设计生图 14`、`语音转写 5`、`音视频 3`）。
- **按可用显卡筛选**：点击右侧卡型芯片（`T4` / `L4` / `G4` / `A100`），仅查看你手头显卡能流畅运行的模型。
- **15 分钟参考消耗一眼可见**：每行模型右侧都会直观标出推荐卡型与每 15 分钟预估 CU（例如 T4 约 `~0.5 CU/15m`，L4 约 `~1.2 CU/15m`）。

![快速开始：按分类与 L4 显卡筛选开源模型库](/screenshots/zh/03-quickstart-models.png)

### 新增：实时多模态与主动交互模型（`实时多模态`）

GPU.Boats 现已收录 6 款适合持续视觉感知、主动提醒（`Speak / Silence / Delegate`）与全双工语音视频交互的开源模型及显存/CU 体检模型，并配套基于 `vLLM >= 0.11` 与模型原生多模态 chat template 的 **`omni-realtime-eval`** 滑窗离线帧流评测模板（输入 `frames.jsonl`，输出 `decisions.jsonl` 与 `manifest.json`，全局强制 `trust_remote_code=False`）：

| 模型 | 参数量 / 协议 | 推荐显卡 | 运行时与执行范围 |
|---|---|---|---|
| **JoyAI-VL-Interaction**（`jdopensource/JoyAI-VL-Interaction`） | 8B · Apache 2.0 | L4 24GB（FP8） | **支持滑窗帧流评测**（`omni-realtime-eval` / `vLLM >= 0.11`）；在线实时流式使用 `vLLM-Omni` + 外置 ASR/TTS |
| **Qwen3-Omni-30B-A3B**（`Qwen/Qwen3-Omni-30B-A3B-Instruct`） | 30B-A3B MoE · Apache 2.0 | G4 96GB / H100（FP8/BF16） | **支持滑窗帧流评测**（`omni-realtime-eval` / `vLLM >= 0.11`）；未量化原版权重跑 FP8/BF16 |
| **MiniCPM-o 4.5**（`openbmb/MiniCPM-o-4_5`） | 9B · Apache 2.0 | A100（BF16）/ L4 或 12GB（GGUF） | **显存体检 + 独立运行时**：需 `llama.cpp-omni`（`-gguf`）或自定义代码（批处理 vLLM 预检拦截） |
| **MOSS-VL-Realtime**（`OpenMOSS-Team/MOSS-VL-Realtime`） | 11.3B · Apache 2.0 | L4 24GB（FP8/NF4） | **显存体检 + 独立运行时**：需独立 `SGLang-Omni` 服务端与 `-SGLANG` 转换权重（批处理 vLLM 预检拦截） |
| **Realtime-Venus**（`inclusionAI/Realtime-Venus`） | 9B · Apache 2.0 | A100 40GB（BF16） | **显存体检 + 独立运行时**：需官方全双工 Harness 运行时（40K 长视频记忆 + 异步委派） |
| **Gander**（`Gander-Omni/Gander`） | 9B 级 · Apache 2.0 | A100 / G4（单卡合并） | **显存体检 + 独立运行时**：需官方 `Omni-Interaction-Agent` 双模型 Thinker/Talker/ASR 运行时 |

> **NOTE**
>
> 当前 Scale-to-Zero 按需端点（`/v1/chat/completions`、`/embeddings`、`/rerank`）仅处理**纯文本**请求，收到多模态图文消息会明确拒绝（`422`）。离线多模态帧流评测请使用 `omni-realtime-eval` 模板；实时全双工音视频交互请配合各模型上游专用流式运行时部署。

选中想要运行的模型后，点击右下角 **「下一步：检查显存与费用 →」**。

---

## 第 2 步：显存安全体检与 CU 预算护栏

进入第 2 步后，GPU.Boats 会自动调用后端 **VRAM & CU 体检器**，实时计算当前模型权重 + KV Cache + 推理框架运行时开销，并给出直观的安全进度条：

![第 2 步：显存安全体检、卡型切换与 15 分钟 CU 预估](/screenshots/zh/03-vram-cu-preflight.png)

### 体检器为你守住 3 条底线

1. **硬件架构自动拦截（前端提示 + 后端强门禁）**：例如 NVIDIA T4（Turing，CC 7.5）与 A100（Ampere，CC 8.0）均不支持原生 FP8 硬件算子；如果选择 T4 或 A100 运行 FP8 权重，前后端都会确定性阻断提交（`422 UNSUPPORTED_QUANTIZATION`），提示你切换至 **L4 / G4 / H100** 或改用 AWQ-4bit / BF16 / FP16。
2. **显存余量可视化**：绿色进度条直观显示 `预计占用 GB / 显卡总显存 GB`（例如 `8.05 GB / NVIDIA T4 16 GB (50%)`），随时可点击切换 `T4 16GB`、`L4 24GB`、`G4 96GB`、`A100 40GB` 实时对比占用率与单次费用。
3. **跑完自动释放回 `0 CU` + 预算硬上限**：右侧费用卡明确展示 **每 15 分钟参考 CU**、当前账号可用余额以及本次任务的 **CU 预算硬上限与最长运行时间**。**「跑完自动释放回 0 CU」** 是控制平面调度器始终强制开启的内置安全保障（卡片上的绿色状态标识为只读展示，不可关闭），任务结束或超时瞬间便会自动回收远端 GPU 实例。

### 上传输入文件（如需）

对于批处理模板（如 `embedding-batch` 需要 `input.jsonl`、`llm-batch-inference` 需要 `prompts.jsonl`），直接在左下角 **「上传输入文件」** 卡片拖入或选择本地文件即可。文件会先暂存至控制平面（受 `GPU_BOATS_MAX_ARTIFACT_BYTES` 限制），任务调度时自动分发至远端节点工作目录。

确认无误后，点击 **「发起批处理任务」**（或点击下方 **「部署按需 API 端点」** 直接转为在线接口，详见 [第 04 章](/zh/docs/model-endpoints/)）。

---

## 第 3 步：任务监控、实时脱敏日志与 SHA-256 产物下载

任务提交后，你可以在左侧 **「计算任务」** 页面统一查看工作区内的全部历史与运行中任务。支持按关键词（快捷键 `/` 聚焦）、状态、算力平台与模板多维度组合筛选与分页浏览：

![计算任务治理列表与释放审计状态](/screenshots/zh/03-jobs-table.png)

每一条任务记录除了展示执行状态（`排队中` / `运行中` / `执行成功` / `已取消` / `失败`），还会独立展示 **「释放审计」** 列：
- **`已确认释放`**：控制平面已调用远端停止接口并二次核验该实例彻底消失，确保不再产生费用。
- **`待清理` / `未知`**：若网络中断导致清理未确认，调度器会自动重试并冻结对应账号防止漏扣费。

### 打开抽屉检查器：看日志、下产物、一键复用配置

点击任务表格中的任意一行，右侧会滑出 **任务抽屉检查器**：

![任务抽屉检查器：实时脱敏日志与 SHA-256 产物校验下载](/screenshots/zh/03-job-inspector-logs.png)

- **脱敏执行日志**：前端任务抽屉通过每 2 秒增量 HTTP 轮询（`GET /api/v1/jobs/{id}/logs`）读取最新输出；如需实时推送，后端同样提供标准 SSE 流式接口（`GET /api/v1/jobs/{id}/logs/stream`）。所有输出在落盘前均经过流式重叠 `LogSanitizer` 过滤，自动擦除 Bearer Token、API Key 与多行 SSH/PEM 私钥，支持关键词搜索、暂停滚动与一键复制。
- **任务产物与 SHA-256 完整性校验**：底部列出所有自动回传的输出产物（如 `smoke_result.json`、`embeddings.jsonl`、`manifest.json`）与文件大小、SHA-256 摘要，点击 **「下载产物」** 即可获取。
- **一键复用配置**：点击底部 **「复制配置创建新任务」**，可自动带入相同的模板、算力平台、卡型与预算配置，方便快速迭代参数。
- **运行中随时取消**：如果任务尚在排队或执行中，可在抽屉内点击 **「取消任务」**，控制平面会立即向远端下发中止指令并强制回收算力。

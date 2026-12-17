# Proposal（变更提案）

## Why

GPU.Boats 已经具备扎实的多平台调度、Google Colab 常驻保活、CU 预算熔断、加密凭证池与持久化对象存储等基础设施，但目前常驻端点仅支持文本/向量/精排模型，且每次唤醒仅尝试单一固定卡型一次。与此同时，在紧缺的 Colab GPU 上运行最新无审查开源动漫与插画模型（如 `WAI-ANIMA`、`Anima-Turbo`、`WAI-Illustrious`、`Qwen-Image-2.1`）仍需要手工维护抢卡脚本，且直接暴露复杂的 ComfyUI 节点连线面板——而用户的真实诉求是“能自动抢卡保活，像 GPT 一样直接打字出图”。

## What Changes

- **单账号多档显卡抢占与后台蹲卡引擎**：
  - 扩展 Colab Provider 支持 `--high-mem`（A100 等高内存档位刚需）以及快速切档模式（`COLAB_CLI_ASSIGN_RETRIES=0`），避免单档缺卡时卡死在 CLI 内部重试。
  - 为端点新增有序显卡回退链（如 `L4 -> A100 (high_mem) -> T4`），各档间强制安全冷却；整轮缺卡时可进入后台 `hunting` 状态按防风控间隔低频退避重试，支持随时取消（0 CU）与超时退出；抢到卡后按实际获取的 `active_accelerator` 精确计费与匹配显存策略。
- **常驻无头生图服务（`capability = "image"`，`engine = "comfyui"`）**：
  - 新增 `image` 端点能力，远端运行纯环回（`127.0.0.1`）无头 ComfyUI Worker，复用现有 Vault 加密 `WORKER_TOKEN` 鉴权，**零公网端口、零 Cloudflare Tunnel**。
  - 支持单张抢到手的 GPU 槽位按需从 Hugging Face 懒下载权重并在显存中热切换模型，首版预置 4 个主力模型：`WAI-ANIMA`、`Anima-Turbo`、`WAI-Illustrious v17`、`Qwen-Image-2.1`。
  - 在服务端固化文生图（`txt2img`）、经典图生图（`img2img`）与指令式换装修图（`Qwen-Image-2.1` `edit`）的 ComfyUI API 工作流模板，对终端用户彻底隐藏节点图。
  - 提供 OpenAI 兼容的 `/api/v1/endpoints/{id}/images/generations` 与 `/api/v1/endpoints/{id}/images/edits` 接口以及画廊管理 API；二进制图片通过 Provider 文件上传/下载通道传输，全部成图与参数自动持久化至 `ArtifactObjectStore`（本地 FS 或 S3/R2）。
- **原生 React 极简画室（Image Studio）**：
  - 在 Web 控制台新增 **Image Studio（极简画室）** 页面：顶部展示抢卡/保活状态条、实际卡型与当日 CU 消耗；中部为永久画廊（关机后仍可浏览、下载、一键“复刻参数”或“设为底图继续画”）；底部为极简打字输入框（模型切换、比例、批次、折叠式高级参数及参考图上传）。
- **预检与生命周期统一接入**：
  - 放开端点预检对 `capability="image"` 的批处理硬拦截，补齐 `T4 / L4 / A100` 显存评估与 `comfyui` 自动路由。
  - 将 `comfyui` 后端与 `hunting` 状态完整并入现有 `scale_to_zero` / `always_on` 生命周期、日/月预算熔断、Kill Switch 与重启恢复流程。
- **本期明确不做（留待后续迭代）**：
  - 中文输入自动转英文/Danbooru Tag 的外部 LLM 润色功能。
  - 跨账号或跨平台抢卡池（本期聚焦单账号以保持现有单账号原子预算/并发锁简洁可控）。

## Capabilities

### New Capabilities
- `gpu-preemption-hunting`：单账号多档显卡回退抢占（含 Colab `--high-mem` 与快速切档）、带防风控冷却退避与取消能力的后台 `hunting` 状态，以及基于实际获取卡型 `active_accelerator` 的精准 CU 计费与显存适配。
- `image-studio-serving`：基于纯环回无头 ComfyUI Worker 的常驻 `capability="image"` 端点、4 款预置模型（`WAI-ANIMA`、`Anima-Turbo`、`WAI-Illustrious v17`、`Qwen-Image-2.1`）的按需懒下载与显存热切、文生图/图生图/指令修图固化模板、OpenAI 兼容图片 API、`ArtifactObjectStore` 永久画廊持久化及原生 React 极简画室。

### Modified Capabilities
- `endpoint-model-preflight`：解除 `capability="image"` 端点的“仅限批处理模板”拦截，增加 `comfyui` 智能路由、4 款预置生图模型及 `T4/L4/A100` 显存与低显存风险评估。
- `endpoint-always-on-lifecycle`：将 `comfyui` 纳入统一受支持后端列表，定义 `hunting` 状态与手动休眠/取消、预算熔断、GPU Kill Switch 及基于回退链的断线自愈协同行为。

## Impact

- **后端（`src/gpu_boats/`）**：
  - `image_presets.py`（新增）、`models.py`、`storage.py`：新增生图预设注册表、`image` 能力、`comfyui` 引擎、`hunting` 状态、回退链/蹲卡配置、实际卡型字段以及 `image_generations` 画廊元数据表。
  - `providers/base.py`、`providers/colab.py`、`providers/mock.py`：为 `create_runtime` 增加 `high_mem` 与 `fast_fail` 参数，并在 `MockProvider` 中支持确定性模拟抢卡失败与合成 PNG 出图（0 CU 测试）。
  - `endpoints.py`、`estimator.py`、`api.py`、`services.py`、`cli.py`：实现抢卡回退与后台蹲卡循环、无头 ComfyUI Worker 引导与懒下载管理、文件通道图片传输与落盘、OpenAI 图片路由及画廊增删查接口。
- **前端（`web/src/`）**：
  - 新增 `ImageStudioView.tsx` 并在 `App.tsx` 中接入导航；在 `EndpointsView.tsx` 中增加图片端点、回退链与蹲卡状态展示与操作。
- **安全与运维**：
  - 严格维持远端仅 `127.0.0.1` 环回监听、AES-256-GCM 加密 Worker Token、子进程日志先脱敏后落盘，以及默认 `MockProvider` 零 CU 自动化测试红线。

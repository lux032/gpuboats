# Proposal

## Why

GPU.Boats 的开源生图画室（Image Studio）已跑通基础闭环，但当前实现存在三项显著瓶颈，阻碍其向高阶生图（如 **MiniMax H3-Image**）及下一阶段视频模型（如 **MiniMax H3-Video**）演进：
1. **模型列表静态写死**：仅硬编码 4 款图片模型（`wai-anima`、`anima-turbo`、`wai-illustrious`、`qwen-image-2.1`），且在端点唤醒时烘焙进远端 Worker 脚本，既无法扩展新架构强图模型，也不支持用户挂载自定义 Hugging Face 权重或 LoRA。
2. **抢卡顺序缺乏前端编排能力**：后端虽已支持有序 `accelerator_fallback` 与逐档 `high_mem`，但画室一键创建写死为 `L4 → A100 → T4`（截断了性价比极高的 96 GB Blackwell `G4` 且混入跑不动大模型的 `T4`），用户无法在面板中自由增删、排序卡型或独立开关 High-RAM。
3. **同步阻塞链路无法承载大权重与长生成**：MiniMax H3 系列单套权重达 45–50 GiB（共享 25 GiB `Qwen3-VL-32B` 文本编码器），首次下载与推理耗时远超同步 HTTP 交互体验上限，亟需异步任务状态机与实时阶段/步数进度回报，同时为第二期接入视频生成奠定统一底座。

## What Changes

本变更作为两期演进的**第一期（`media-studio-foundation`）**，在保持现有 `capability="image"` + `engine="comfyui"` 端点与 OpenAI 兼容图片 API 向后兼容的前提下，将极简生图画室升级为可扩展的统一媒体工坊底座，并首发打通 **MiniMax H3-Image**：

- **手动抢卡顺序与策略编排面板**：
  - 在画室顶部及端点编辑弹窗中提供可视化的 GPU 回退链编辑器：支持增删平台可用 GPU 档位（含 `G4`、`H100`、`A100`、`L4`、`T4` 等）、上移/下移调整抢卡优先级、逐档独立开关 `High-RAM`、编辑蹲卡退避/最大时长与绑定账号。
  - 提供常用策略快捷模板（如「日常省钱画图：`L4 → T4`」与「H3/视频大卡：`G4(HM) → H100(HM) → A100(HM) → L4(HM)`」），并修复端点编辑弹窗中 `engine` 选项缺失 `comfyui` 的问题。
- **可扩展模型与 LoRA 注册表 + 热卡动态下发**：
  - 将静态 4 模型常量升级为声明式内置目录 + SQLite 持久化的用户自定义 Hugging Face 模型与 LoRA 注册表（按受控架构家族绑定：`sdxl`、`anima`、`qwen_image`、`minimax_h3_image`，并预留第二期视频家族扩展位）。
  - 远端 ComfyUI Worker 改为在每次任务请求中动态接收已校验的模型与 LoRA 资产清单并按需懒下载，**新增或切换自定义模型/LoRA 无需重启或释放热卡**。
  - 支持**卡型自适应权重变体解析**：同一模型预设按实际获取的 `active_accelerator` 自动匹配最佳量化权重（如 `G4` Blackwell 优先 `nvfp4`/`int8`，`A100`/`H100`/`L4` 自动使用 `pruned_int8_convrot` 避免非 Blackwell 模拟降速），并在磁盘 LRU 回收时按引用保护共享大编码器（如 `Qwen3-VL-32B`）。
- **异步生成任务队列与实时进度**：
  - 新增持久化异步生成任务表与非阻塞提交/轮询/取消 API，实时追踪 `queued → downloading → running (step/total) → uploading → succeeded / failed / cancelled` 状态，刷新页面不丢失进行中的任务；既有同步 `/images/generations` 与 `/images/edits` 保持兼容。
- **MiniMax H3-Image 首发接入与多图参考编辑**：
  - 基于 ComfyUI `v0.49.0` 原生节点（零第三方自定义节点，守住 `--disable-all-custom-nodes` 安全红线）接入 `Comfy-Org/MiniMax-H3-Image`，支持 6 步蒸馏文生图及最多 4 张参考图的多图参考编辑（`ReferenceLatent` 链，暂不捆绑 27B Prompt Enhancer）。
  - 画室 UI 升级支持按类别/家族筛选模型、显示当前显卡与模型兼容性、选择 LoRA 及强度、多张参考图上传与异步进度条展示。

**范围外（留待第二期 Video Change）**：
- MiniMax H3-Video（`T2V` / 首尾帧 `FL2VA` / `Ref2VA`）、`CreateVideo` + `SaveVideo` 音视频管线、4/8 步视频 Turbo LoRA 预设与 MP4/WebM 视频流式播放画廊将在第二期直接复用本期底座叠加实现，本期仅在数据结构（如 `media_kind`、异步任务模型、共享 `Qwen3-VL-32B` 资产标识）中保持平滑向前兼容。

## Capabilities

### New Capabilities
- `media-model-catalog`: 声明式媒体模型目录、卡型自适应权重解析、用户自定义 Hugging Face 模型与 LoRA 注册管理及向远端热卡动态下发资产清单的能力。
- `media-async-generation`: 持久化的异步媒体生成任务队列、下载/采样阶段进度追踪、任务取消与重启恢复收敛，以及非阻塞 Studio 提交/查询 API。

### Modified Capabilities
- `gpu-preemption-hunting`: 扩展控制台对有序 `accelerator_fallback` 回退链、逐档 `high_mem`、蹲卡配置与策略快捷模板的可视化编排需求。
- `image-studio-serving`: 将单卡 ComfyUI 端点从静态 4 模型扩展为动态多模型 + LoRA 热切工坊，新增 **MiniMax H3-Image**（文生图 + 多图参考编辑）、硬件自适应量化、大编码器共享保护 LRU 与多图参考上传/画室体验升级。

## Impact

- **后端模块**：
  - [src/gpu_boats/image_presets.py](file:///home/ubuntu/ds-workspace/gpuboats/src/gpu_boats/image_presets.py)：升级为声明式模型/LoRA 目录与多架构（含 `minimax_h3_image`、`ReferenceLatent`、LoRA 加载）工作流构建器，增加按 `active_accelerator` 解析权重变体的纯函数。
  - [src/gpu_boats/models.py](file:///home/ubuntu/ds-workspace/gpuboats/src/gpu_boats/models.py) & [src/gpu_boats/storage.py](file:///home/ubuntu/ds-workspace/gpuboats/src/gpu_boats/storage.py)：新增 `media_custom_models`、`media_custom_loras` 与 `media_generation_tasks` 表及幂等迁移；扩展 `image_generations` 记录所用 LoRA 与多参考图元信息。
  - [src/gpu_boats/endpoints.py](file:///home/ubuntu/ds-workspace/gpuboats/src/gpu_boats/endpoints.py)：升级远端 ComfyUI Worker 支持动态资产清单、LoRA 下载与挂载、`/generate` 异步任务进度查询与取消、更精细的显存/磁盘 LRU 回收，以及 `mock` 模式确定性异步模拟。
  - [src/gpu_boats/services.py](file:///home/ubuntu/ds-workspace/gpuboats/src/gpu_boats/services.py) & [src/gpu_boats/api.py](file:///home/ubuntu/ds-workspace/gpuboats/src/gpu_boats/api.py)：统一经 Service 层暴露模型/LoRA CRUD、异步任务提交/轮询/取消、多图参考编辑与兼容旧版 `/api/v1/image-presets` 接口。
- **前端模块**：
  - [web/src/components/ImageStudioView.tsx](file:///home/ubuntu/ds-workspace/gpuboats/web/src/components/ImageStudioView.tsx)、[web/src/components/EndpointsView.tsx](file:///home/ubuntu/ds-workspace/gpuboats/web/src/components/EndpointsView.tsx)、[web/src/lib/api.ts](file:///home/ubuntu/ds-workspace/gpuboats/web/src/lib/api.ts)、[web/src/lib/i18n.ts](file:///home/ubuntu/ds-workspace/gpuboats/web/src/lib/i18n.ts)：新增抢卡链编排抽屉/组件、模型目录与自定义模型/LoRA 管理抽屉、多参考图上传区与异步生成进度队列条。
- **安全与架构红线**：继续保持纯环回（`127.0.0.1` + `WORKER_TOKEN`）、`--disable-all-custom-nodes`、静态参数化 SQL、单写进程 `aiosqlite` WAL 与 `MockProvider` 零 CU 自动化测试覆盖。

# Proposal

## Why

GPU.Boats 媒体画室当前内置 5 款生图预设（3 款二次元与 2 款通用大模型），缺乏兼顾**原生 2K 高分辨率、真实去“AI 塑料感”东亚/日系人像质感、以及宽松写真尺度**的轻量开源现代写实模型。`MOSS-Image (SFT)`（OpenMOSS 5B DiT，Apache 2.0，由 `Comfy-Org/MOSS-Image` 官方打包）已被 ComfyUI `v0.49.0` 原生支持，体量仅 `12.11 GiB`（共享 `Qwen3.5-9B` 编码器），能以零第三方自定义节点的方式直接补齐这一核心能力，并开放 `moss_image` 家族供用户后续热挂社区亚洲人像微调模型与 LoRA。

## What Changes

- **新增受控架构家族 `moss_image`**：在预设目录、控制面校验、SQLite 持久化与前端类型中将 `MediaFamily` 扩展为包含 `moss_image`。
- **内置 `moss-image-sft` 预设（`MOSS-Image SFT`）**：
  - 使用 `Comfy-Org/MOSS-Image` 官方分片单文件权重：`diffusion_models/moss_image_sft_int8_convrot.safetensors`（5.04 GiB）+ 共享 `text_encoders/qwen3.5_9b_w4a8_gptq.safetensors`（6.84 GiB）+ 共享 `vae/flux2-vae_small.safetensors`（0.23 GiB），总计 `12.11 GiB`。
  - 默认竖版人像画幅 `1024x1536`（按 16 像素对齐），推荐画幅覆盖至原生 2K（`1024x1536`、`1344x1792`、`1536x2048`、`1536x1536`、`2048x2048`、`1536x1024`），默认采样参数对齐官方 ComfyUI 模板（`steps=25`、`cfg=2.5`、`sampler="er_sde"`、`scheduler="simple"`），支持 `txt2img` 与 `img2img` 及最多 4 个 `moss_image` 家族 LoRA。
  - 文本提示词直接经 `CLIPLoader(type="moss_image")` + `CLIPTextEncode` 原词编码，**不默认启用对齐 LLM 提示词扩写（`TextGenerateV2`），默认负向提示词不含 `nsfw`**，避免误过滤写真与艺术人像提示词。
- **纯原生 ComfyUI `v0.49.0` 工作流与启动节点校验扩展**：
  - 在控制面与远端无头 ComfyUI Worker 的固化工作流渲染器中接入 `moss_image` 分支，使用 `EmptyFlux2LatentImage`（匹配 FLUX.2 潜空间通道结构）与 16 像素画幅对齐，超过 `4.2MP` 自动切换 `VAEDecodeTiled`。
  - 在远端 Worker 启动校验（`_validate_comfyui_nodes`）中追加 `EmptyFlux2LatentImage` 与 `CLIPLoader` `type="moss_image"` 检查，继续严格保持 `--disable-all-custom-nodes`。
- **SQLite 自定义模型/LoRA 表幂等迁移**：为既有数据库中的 `media_custom_models` 与 `media_custom_loras` 表执行幂等表重建迁移，放宽 `family` 的 `CHECK` 约束以支持注册自定义 `moss_image` 微调底模（如 `MOSS-Image Base` 或社区衍生）及亚洲人像 LoRA。
- **前端画室集成**：在 `web/src/lib/api.ts`、`ImageStudioView.tsx` 与 `ModelBrandLogo.tsx` 中支持 `moss_image` 家族展示、自定义注册下拉项及 OpenMOSS 品牌标识映射。

## Capabilities

### New Capabilities
<!-- 本次变更聚焦于扩展既有媒体模型目录与画室推理能力，不引入全新顶级能力域 -->

### Modified Capabilities
- `media-model-catalog`: 扩展声明式内置模型目录以包含 `moss-image-sft`，扩展受控架构家族枚举及 SQLite 持久化约束以支持 `moss_image` 自定义模型与 LoRA 注册及共享编码器/VAE 继承。
- `image-studio-serving`: 扩展锁定版本 ComfyUI `v0.49.0` 远端无头 Worker 的原生节点校验与服务端固化工作流模板，支持 `moss_image` 家族基于 `EmptyFlux2LatentImage`、`CLIPLoader(type="moss_image")`、16 像素画幅对齐及 `LoraLoaderModelOnly` 的 `txt2img`/`img2img` 推理。

## Impact

- **后端代码**：`src/gpu_boats/image_presets.py`、`src/gpu_boats/endpoints.py`、`src/gpu_boats/models.py`、`src/gpu_boats/services.py`、`src/gpu_boats/storage.py`。
- **前端代码**：`web/src/lib/api.ts`、`web/src/components/ImageStudioView.tsx`、`web/src/components/ModelBrandLogo.tsx`（如有品牌匹配补充）。
- **数据库兼容性**：`media_custom_models` 与 `media_custom_loras` 需幂等迁移以更新 SQLite `CHECK(family IN (...))` 约束，对既有记录零数据丢失。
- **外部模型资产**：全部权重来自公开 Apache 2.0 仓库 `Comfy-Org/MOSS-Image`（无 Hugging Face gated 限制），且 `qwen3.5_9b_w4a8_gptq.safetensors` 与既有 `MINIMAX_H3_PROMPT_EXPANDER_ASSET` 文件名一致，可跨预设共享缓存。
- **测试范围**：需补充/更新 `tests/test_image_presets.py`、`tests/test_image_worker.py`、`tests/test_models_media_studio.py`、`tests/test_storage_media_studio.py`、`tests/test_api_media_studio.py` 及前端构建校验。

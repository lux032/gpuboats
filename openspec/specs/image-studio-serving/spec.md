# image-studio-serving Specification

## Purpose

通过远端纯环回无头 ComfyUI Worker、单卡多模型按需懒下载与显存热切、OpenAI 兼容图片生成与编辑 API、`ArtifactObjectStore` 永久画廊持久化以及原生 React 极简画室，为 GPU.Boats 提供免节点图的常驻开源生图体验。

## Requirements

### Requirement: 基于纯环回无头 ComfyUI Worker 的常驻 `capability="image"` 端点
系统 SHALL 支持 `capability="image"` 且 `engine="comfyui"`（或 `engine="auto"` 自动解析为 `comfyui`）的端点，在远端仅于 `127.0.0.1` 启动无头 ComfyUI 并经现有 `WORKER_TOKEN` 环回封装鉴权，禁止暴露任何公网端口或外部隧道。

#### Scenario: 在抢到的 GPU 上引导无头 ComfyUI 环回 Worker
- **WHEN** `capability="image"` 端点在 Colab 或 SSH GPU 上唤醒
- **THEN** `EndpointManager` 安装锁定版本的纯净 ComfyUI（不装任意第三方自定义节点），仅在 `127.0.0.1:8188` 按实际卡型匹配显存参数启动（T4 用 `--lowvram`、L4 用 `--normalvram`、A100 用 `--highvram`），启动 `WORKER_TOKEN` 保护的环回 HTTP Worker，待 `/healthz` 确认 ComfyUI 就绪后将端点置为 `warm`

#### Scenario: `mock` 模式下零 CU 确定性模拟出图
- **WHEN** 图片端点运行于 `provider_mode="mock"`
- **THEN** 唤醒以 `0 CU` 成功完成，文生图与图生图请求返回确定性有效 PNG 图片，并完整走通 `ArtifactObjectStore` 与 SQLite 画廊持久化链路

### Requirement: 动态媒体模型目录的按需懒下载与显存热切
单个已预热的媒体端点 SHALL 通过按需从 Hugging Face 懒下载与自动显存热切换服务全部内置预设（含原有 4 款生图预设、`minimax-h3-image` 与 `moss-image-sft`）以及用户注册的自定义模型与 LoRA，切换模型或新增自定义资产不得重启或释放远端 GPU 运行时。

#### Scenario: 首次调用懒下载并在同一张热卡上热切换模型
- **WHEN** 用户先用 `wai-anima` 生成图片，随后在同一个 `warm` 端点上改用 `wai-illustrious`、`minimax-h3-image` 或 `moss-image-sft` 生成图片
- **THEN** 远端 Worker 仅在各模型首次使用时下载其权重，在同一远端 GPU 槽位上自动卸载旧权重并加载新模型完成出图，整个过程不释放 VM

#### Scenario: 远端磁盘不足时自动按 LRU 回收闲置模型缓存
- **WHEN** 触发模型或 LoRA 懒下载且远端工作目录剩余磁盘空间低于 `15 GiB`（或低于待下载单文件体积加 `2 GiB` 安全余量）
- **THEN** 远端 Worker 先按 LRU 淘汰非活跃模型的主权重文件与闲置 LoRA，同时优先保留活跃或被多模型引用的共享文本编码器（如 `Qwen3-VL-32B`、`qwen3.5_9b_w4a8_gptq`、`qwen_3_06b_base`）与 VAE；若清理后空间仍不足则返回明确的 `INSUFFICIENT_REMOTE_DISK` 错误

#### Scenario: 通过 API 查询预置生图模型目录
- **WHEN** 已鉴权客户端调用 `GET /api/v1/image-presets` 或 `GET /api/v1/media-studio/models`
- **THEN** 接口返回包含原有 4 款模型、`minimax-h3-image`、`moss-image-sft` 及用户自定义模型的元数据，涵盖支持模式（`txt2img`/`img2img`/`edit`）、默认采样器/步数/CFG、推荐画幅比例、LoRA 家族标识及各 GPU 适配说明

### Requirement: 服务端固化的文生图、图生图与指令修图工作流模板
远端 Worker SHALL 基于校验后的结构化参数渲染服务端固化的 ComfyUI API 工作流 JSON，支持文生图（`txt2img`）、经典参考图重绘（`img2img` + `denoise`）、指令式与多图参考修图（`qwen-image-2.1` 与 `minimax-h3-image` 的 `edit`）以及受控 LoRA 节点挂载，并继续拒绝用户提交任意自定义节点图。

#### Scenario: 无节点暴露地执行文生图批次抽卡
- **WHEN** 客户端提交 `preset_id="wai-anima"` 或 `preset_id="minimax-h3-image"` 的 `txt2img` 请求（包含 `prompt`、可选 `negative_prompt`、`width`、`height`、`batch_size` `1..4`、可选 `loras` 及可选 `seed`）
- **THEN** Worker 渲染对应家族的固化 ComfyUI 原生工作流，在远端 GPU 完成批次生成并将 PNG 写入 `/content/gpuboats_out/`，返回文件路径与实际使用的 Seed 列表

#### Scenario: 校验参考图后执行经典 `img2img` 重绘
- **WHEN** 客户端上传合法的 PNG/JPEG/WebP 参考图（`<= 16 MiB`、单边 `<= 4096px`）并以 `mode="img2img"`、`denoise=0.65` 发起请求
- **THEN** 控制面校验图片魔数与尺寸，经 `provider.upload_file` 上传底图，由远端 Worker 执行固化 `img2img` 工作流并返回重绘结果

#### Scenario: 在 `qwen-image-2.1` 上执行指令式修图并拦截不支持该模式的预设
- **WHEN** 客户端上传参考图并指定 `preset_id="qwen-image-2.1"`、`mode="edit"` 与修图指令
- **THEN** Worker 执行固化的 Qwen-Image 指令修图工作流；若对仅支持 `txt2img`/`img2img` 的预设请求 `mode="edit"`，API 返回 HTTP `422`（`UNSUPPORTED_IMAGE_MODE`）

#### Scenario: 在 `minimax-h3-image` 上执行多图参考修图并拦截超限数量
- **WHEN** 客户端上传 1 至 4 张合法参考图并指定 `preset_id="minimax-h3-image"`、`mode="edit"` 与修图指令
- **THEN** Worker 通过 ComfyUI 原生 `MiniMaxH3ImageConditioning` 节点注入全部参考图并配合 `ConditioningZeroOut` 执行修图；若参考图数量超出预设上限，API 返回 HTTP `422`（`TOO_MANY_REFERENCE_IMAGES`）

### Requirement: OpenAI 兼容图片 API 与文件通道二进制传输
控制面 SHALL 提供 OpenAI 兼容的 `/api/v1/endpoints/{id}/images/generations` 与 `/api/v1/endpoints/{id}/images/edits` 接口（支持单图 `image` 与多图 `images` 上传以及可选 `loras` 扩展字段），并通过 Provider 文件上传/下载通道传输图片二进制内容，避免多图批次触碰环回 JSON 响应上限。

#### Scenario: 调用 OpenAI 兼容文生图接口
- **WHEN** 已鉴权客户端（或 OpenAI SDK）向 `POST /api/v1/endpoints/{id}/images/generations` 提交 `model`、`prompt`、`n`、`size` 及 `response_format`（`"url"` 或 `"b64_json"`）
- **THEN** 控制面获取端点租约并调用远端生图 Worker，经 `provider.download_file` 拉回成图并存入 `ArtifactObjectStore`，返回标准 OpenAI `{"created": ..., "data": [...]}` 响应且附带 GPU.Boats `generation_id` 与 `seeds`

#### Scenario: 上传多张参考图调用图片编辑接口
- **WHEN** 客户端向 `POST /api/v1/endpoints/{id}/images/edits` 以 multipart 上传 1 至 4 张合法图片（支持重复 `image` 字段或 `images` 字段）并指定支持多图参考的模型
- **THEN** 控制面逐张校验魔数与分辨率并上传至远端输入目录，完成编辑后将结果归档至 `ArtifactObjectStore` 并记录全部参考图摘要

#### Scenario: 拦截非法格式或超限体积的图片编辑上传
- **WHEN** 客户端向 `POST /api/v1/endpoints/{id}/images/edits` 上传非图片伪造文件、超过 `16 MiB` 的单图文件或超过 `4` 张参考图
- **THEN** API 在触达远端 Provider 之前即返回 HTTP `400`、`413` 或 `422` 拒绝请求

### Requirement: 基于 `ArtifactObjectStore` 与 SQLite 的永久画廊持久化
每次成功的图片生成 SHALL 将成图连同 SHA-256 校验和写入 `ArtifactObjectStore`（本地 FS 或 S3/R2），并在 SQLite `image_generations` 表中持久化完整复现参数，确保画廊历史在 GPU 停机或重建后依然完整可用。

#### Scenario: 端点休眠至 0 CU 后仍可浏览、下载与删除历史画廊
- **WHEN** 图片端点休眠至 `0 CU` 后，有权限的用户调用 `GET /api/v1/image-studio/generations`、下载 `GET /api/v1/image-studio/generations/{gen_id}/images/{index}` 或调用 `DELETE /api/v1/image-studio/generations/{gen_id}`
- **THEN** 列表与图片下载直接从 SQLite 与 `ArtifactObjectStore` 返回（携带 `X-Content-Type-Options: nosniff`），删除操作同步清理数据库记录与底层存储对象

### Requirement: 控制台原生 React 极简画室（免节点图界面）
Web 控制台 SHALL 提供专属 **Media Studio / Image Studio（开源极简画室）** 页面，整合顶部可编排抢卡/保活状态条、可扩展模型与 LoRA 选择器、多参考图输入区、异步生成进度队列条与中部永久画廊，支持一键复刻参数与设为底图继续创作。

#### Scenario: 在极简画室完成抢卡、出图与画廊二次创作
- **WHEN** 用户打开画室，点击休眠图片端点的 **抢卡启动**（或先通过抢卡配置抽屉自定义回退链如 `G4(HM) -> H100(HM) -> A100(HM) -> L4(HM)` 后启动），选择内置预设（原有 4 款或 `MiniMax H3-Image`）或已注册自定义模型及 LoRA，设置画幅比例并提交文生图或多参考图编辑
- **THEN** 顶部状态条实时显示蹲卡/启动/已就绪状态、实际获取卡型徽章与 CU 消耗，界面通过异步任务条实时展示模型下载与采样步数进度，成图自动展示在永久画廊中，点击 **复刻参数** 或 **设为底图** 可直接回填至输入区，全程不暴露任何节点图

### Requirement: MiniMax H3-Image 原生 ComfyUI 预设与卡型安全约束
系统 SHALL 内置 `minimax-h3-image` 预设，使用 `Comfy-Org/MiniMax-H3-Image` 官方量化单文件权重（6 步蒸馏默认配置、支持 `txt2img` 与最多 4 张图的 `edit` 模式、默认不强制加载 27B Prompt Enhancer），并仅依赖锁定版本 ComfyUI 的原生内置节点执行。

#### Scenario: 在高显存 GPU 上以 6 步默认参数运行 MiniMax H3-Image
- **WHEN** 端点在 `G4`、`H100`、`A100` 或 `L4`（建议 High-RAM）上运行 `minimax-h3-image`
- **THEN** Worker 自动选用匹配该卡型的量化 DiT 与共享 `Qwen3-VL-32B` 文本编码器及 VAE，在关闭全部第三方自定义节点（`--disable-all-custom-nodes`）的前提下通过原生节点完成生成

#### Scenario: 在显存不足的 T4 端点上阻止或明确预警运行 MiniMax H3-Image
- **WHEN** 客户端向当前 `active_accelerator="T4"` 的端点提交 `minimax-h3-image` 生成请求
- **THEN** 控制面在预检阶段返回明确的 HTTP `422`（`ACCELERATOR_INCOMPATIBLE_WITH_MODEL`）并提示切换至 `G4`/`H100`/`A100`/`L4(HM)` 抢卡链，避免远端 OOM 与白耗 CU

### Requirement: MOSS-Image 原生 ComfyUI 预设与工作流约束
系统 SHALL 内置 `moss-image-sft` 预设（`family="moss_image"`），使用 `Comfy-Org/MOSS-Image` 官方分片量化单文件权重（`moss_image_sft_int8_convrot.safetensors` + 共享 `qwen3.5_9b_w4a8_gptq.safetensors` + 共享 `flux2-vae_small.safetensors`），仅依赖锁定版本 ComfyUI 的原生内置节点（含 `CLIPLoader(type="moss_image")` 与 `EmptyFlux2LatentImage`）在关闭全部第三方自定义节点的前提下执行 `txt2img` 与 `img2img` 推理。

#### Scenario: 以纯原生节点执行 MOSS-Image SFT 文生图与 16 像素画幅对齐
- **WHEN** 客户端提交 `preset_id="moss-image-sft"`、`mode="txt2img"` 请求（含任意合法画幅与可选最多 4 个 `moss_image` LoRA）
- **THEN** 控制面与远端 Worker 均渲染使用 `UNETLoader`、`CLIPLoader(type="moss_image")`、`VAELoader`、可选 `LoraLoaderModelOnly`、直连 `CLIPTextEncode`（不插对齐 LLM 提示词扩写节点，默认负向提示词不含 `nsfw`）、按 16 像素对齐的 `EmptyFlux2LatentImage`、`KSampler`（默认 25 步、CFG `2.5`、`er_sde` + `simple`）及 `VAEDecode`（超过 `4.2MP` 自动切换 `VAEDecodeTiled`）的纯原生 ComfyUI 工作流

#### Scenario: 执行 MOSS-Image 图生图重绘并拦截不支持的 edit 模式
- **WHEN** 客户端上传合法参考图并以 `preset_id="moss-image-sft"`、`mode="img2img"`、`denoise=0.65` 发起请求
- **THEN** 工作流将参考图按 16 像素对齐缩放并经 `flux2-vae_small` 编码后执行重绘；若请求 `mode="edit"`，API 在触达远端 GPU 前返回 HTTP `422`（`UNSUPPORTED_IMAGE_MODE`）

#### Scenario: 远端 Worker 启动自检校验 MOSS-Image 所需原生节点与 CLIP 类型
- **WHEN** `capability="image"` 端点在远端启动锁定版本 ComfyUI 并执行启动自检
- **THEN** 自检通过 `/object_info` 确认 `EmptyFlux2LatentImage` 节点存在且 `CLIPLoader` 支持 `"moss_image"` 类型；若缺失则阻止端点进入 `warm` 状态并报错

# Spec Delta

## MODIFIED Requirements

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

## ADDED Requirements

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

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

### Requirement: 四款预置模型目录的按需懒下载与显存热切
单个已预热的图片端点 SHALL 通过按需从 Hugging Face 懒下载与自动显存热切换服务全部 4 款内置预设（`wai-anima`、`anima-turbo`、`wai-illustrious`、`qwen-image-2.1`），切换模型不得重启或释放远端 GPU 运行时。

#### Scenario: 首次调用懒下载并在同一张热卡上热切换模型
- **WHEN** 用户先用 `wai-anima` 生成图片，随后在同一个 `warm` 端点上改用 `wai-illustrious` 生成图片
- **THEN** 远端 Worker 仅在各模型首次使用时下载其权重，在同一远端 GPU 槽位上自动卸载旧权重并加载新模型完成出图，整个过程不释放 VM

#### Scenario: 远端磁盘不足时自动按 LRU 回收闲置模型缓存
- **WHEN** 触发模型懒下载且远端 `/content` 剩余磁盘空间低于 `15 GiB`
- **THEN** 远端 Worker 先按 LRU 淘汰未活跃的模型主权重文件（保留活跃共享编码器与 VAE）再执行下载；若空间仍不足则返回明确的 `INSUFFICIENT_REMOTE_DISK` 错误

#### Scenario: 通过 API 查询预置生图模型目录
- **WHEN** 已鉴权客户端调用 `GET /api/v1/image-presets`
- **THEN** 接口返回 `wai-anima`、`anima-turbo`、`wai-illustrious`、`qwen-image-2.1` 的元数据，包括支持模式（`txt2img`/`img2img`/`edit`）、默认采样器/步数/CFG、推荐画幅比例及各 GPU 适配说明

### Requirement: 服务端固化的文生图、图生图与指令修图工作流模板
远端 Worker SHALL 基于校验后的结构化参数渲染服务端固化的 ComfyUI API 工作流 JSON，支持文生图（`txt2img`）、经典参考图重绘（`img2img` + `denoise`）及指令式换装修图（`qwen-image-2.1` 的 `edit`），并拒绝用户提交任意自定义节点图。

#### Scenario: 无节点暴露地执行文生图批次抽卡
- **WHEN** 客户端提交 `preset_id="wai-anima"` 的 `txt2img` 请求（包含 `prompt`、可选 `negative_prompt`、`width`、`height`、`batch_size` `1..4` 及可选 `seed`）
- **THEN** Worker 渲染固化的 Anima 工作流，在远端 GPU 完成批次生成并将 PNG 写入 `/content/gpuboats_out/`，返回文件路径与实际使用的 Seed 列表

#### Scenario: 校验参考图后执行经典 `img2img` 重绘
- **WHEN** 客户端上传合法的 PNG/JPEG/WebP 参考图（`<= 16 MiB`、单边 `<= 4096px`）并以 `mode="img2img"`、`denoise=0.65` 发起请求
- **THEN** 控制面校验图片魔数与尺寸，经 `provider.upload_file` 上传底图，由远端 Worker 执行固化 `img2img` 工作流并返回重绘结果

#### Scenario: 在 `qwen-image-2.1` 上执行指令式修图并拦截不支持该模式的预设
- **WHEN** 客户端上传参考图并指定 `preset_id="qwen-image-2.1"`、`mode="edit"` 与修图指令
- **THEN** Worker 执行固化的 Qwen-Image 指令修图工作流；若对仅支持 `txt2img`/`img2img` 的预设请求 `mode="edit"`，API 返回 HTTP `422`（`UNSUPPORTED_IMAGE_MODE`）

### Requirement: OpenAI 兼容图片 API 与文件通道二进制传输
控制面 SHALL 提供 OpenAI 兼容的 `/api/v1/endpoints/{id}/images/generations` 与 `/api/v1/endpoints/{id}/images/edits` 接口，并通过 Provider 文件上传/下载通道传输图片二进制内容，避免多图批次触碰环回 JSON 响应上限。

#### Scenario: 调用 OpenAI 兼容文生图接口
- **WHEN** 已鉴权客户端（或 OpenAI SDK）向 `POST /api/v1/endpoints/{id}/images/generations` 提交 `model`、`prompt`、`n`、`size` 及 `response_format`（`"url"` 或 `"b64_json"`）
- **THEN** 控制面获取端点租约并调用远端生图 Worker，经 `provider.download_file` 拉回成图并存入 `ArtifactObjectStore`，返回标准 OpenAI `{"created": ..., "data": [...]}` 响应且附带 GPU.Boats `generation_id` 与 `seeds`

#### Scenario: 拦截非法格式或超限体积的图片编辑上传
- **WHEN** 客户端向 `POST /api/v1/endpoints/{id}/images/edits` 上传非图片伪造文件或超过 `16 MiB` 的文件
- **THEN** API 在触达远端 Provider 之前即返回 HTTP `400` 或 `413` 拒绝请求

### Requirement: 基于 `ArtifactObjectStore` 与 SQLite 的永久画廊持久化
每次成功的图片生成 SHALL 将成图连同 SHA-256 校验和写入 `ArtifactObjectStore`（本地 FS 或 S3/R2），并在 SQLite `image_generations` 表中持久化完整复现参数，确保画廊历史在 GPU 停机或重建后依然完整可用。

#### Scenario: 端点休眠至 0 CU 后仍可浏览、下载与删除历史画廊
- **WHEN** 图片端点休眠至 `0 CU` 后，有权限的用户调用 `GET /api/v1/image-studio/generations`、下载 `GET /api/v1/image-studio/generations/{gen_id}/images/{index}` 或调用 `DELETE /api/v1/image-studio/generations/{gen_id}`
- **THEN** 列表与图片下载直接从 SQLite 与 `ArtifactObjectStore` 返回（携带 `X-Content-Type-Options: nosniff`），删除操作同步清理数据库记录与底层存储对象

### Requirement: 控制台原生 React 极简画室（免节点图界面）
Web 控制台 SHALL 提供专属 **Image Studio（极简画室）** 页面，整合顶部抢卡/保活状态条、底部极简文生图/参考图输入区与中部永久画廊，支持一键复刻参数与设为底图继续创作。

#### Scenario: 在极简画室完成抢卡、出图与画廊二次创作
- **WHEN** 用户打开 **Image Studio**，点击休眠图片端点的 **抢卡启动**，选择预设模型（`WAI-ANIMA`、`Anima-Turbo`、`WAI-Illustrious` 或 `Qwen-Image 2.1`）与画幅比例并输入提示词提交
- **THEN** 顶部状态条实时显示蹲卡/启动/已就绪状态、实际获取卡型徽章与 CU 消耗，成图自动展示在永久画廊中，点击 **复刻参数** 或 **设为底图** 可直接回填至输入区，全程不暴露任何节点图

# Design

## Context

See `proposal.md` for motivation and capability scope.

当前系统架构关键事实与约束（来自代码库与工程契约）：
- 控制面采用单写进程（`Granian --workers 1`）+ `aiosqlite` WAL + `ArtifactObjectStore`（Local FS / S3 / R2），模块依赖受 `tach.toml` 严格管控，所有业务逻辑须经 `services.py` 暴露。
- 现有 `capability="image"` + `engine="comfyui"` 端点在远端仅绑定 `127.0.0.1`，通过 `WORKER_TOKEN` 与 Provider 通道通信，锁定纯净 ComfyUI `v0.49.0` 并强制启用 `--disable-all-custom-nodes`。
- `image_presets.py` 目前硬编码 4 款图片预设，并在 `endpoints.py` 生成远端 Worker 脚本时静态烘焙至 `_CFG['presets']`。
- 后端 `models.py` / `services.py` / `endpoints.py` 已完整支持有序 `accelerator_fallback`（最多 8 档，逐档 `high_mem`）与 `hunting_config`，以及 `PATCH /api/v1/endpoints/{id}` 更新，但前端 `ImageStudioView.tsx` 写死了创建顺序，且 `EndpointsView.tsx` 缺少自由排序与增删档位 UI（同时编辑弹窗漏了 `comfyui` 引擎选项）。
- MiniMax H3-Image（`Comfy-Org/MiniMax-H3-Image`）单套权重约 45–50 GiB（DiT ~21 GiB + `Qwen3-VL-32B` 编码器 ~25 GiB + VAE ~1.2 GiB），其中 `Qwen3-VL-32B` 将与第二期的 `Comfy-Org/MiniMax-H3` 视频模型共享；非 Blackwell 架构（`A100`/`H100`/`L4`）运行 `NVFP4` 会退化模拟，需优先使用 `int8_convrot`，而 Blackwell `G4`（96 GiB VRAM，~10.5 CU/hr）可原生跑 `nvfp4` 或 `int8_convrot`。

## Goals / Non-Goals

**Goals:**
- 建立统一的声明式内置模型 + SQLite 自定义模型/LoRA 目录，支持按 `active_accelerator` 动态解析权重变体并向热卡按需下发，零重启切换。
- 在现有 `capability="image"` + `engine="comfyui"` 端点上以零第三方自定义节点的方式打通 `minimax-h3-image`（文生图 + 最多 4 张参考图编辑）。
- 引入持久化异步生成任务队列与实时进度回报，兼顾首次下载 45 GiB 权重的可观测性与既有同步 OpenAI 图片 API 兼容性。
- 提供跨画室与端点管理复用的可视化抢卡顺序与策略编排 UI，彻底解除写死卡型顺序的限制。
- 在数据结构、资产路径和任务状态机上为第二期 `minimax-h3-video`（T2V / FL2VA / Turbo LoRA / MP4）做好零返工衔接。

**Non-Goals:**
- 本期不实现视频生成工作流（`CreateVideo` / `SaveVideo`）、MP4/WebM 视频存储流式播放或 I2V 首尾帧 UI（留待第二期 Video Change）。
- 本期不加载 `MiniMax-H3-Image-PE`（27B 提示词扩写模型），避免额外增加 ~15 GiB 显存与磁盘负担。
- 本期不开放用户上传或执行任意 ComfyUI 节点图 JSON，也不放开 `--disable-all-custom-nodes`。
- 本期不实现多账号联合抢卡（仍遵守 `gpu-preemption-hunting` 的单账号回退链边界）。

## Decisions

### Decision 1: 统一模型/LoRA 目录与按卡型自适应解析（动态下发替代启动烘焙）

- **方案**：
  - 将 `image_presets.py` 中的 `ImagePresetSpec` 扩展为支持 `media_kind: Literal["image", "video"]`、`family: Literal["anima", "sdxl", "qwen_image", "minimax_h3_image"]`、`max_reference_images: int`、`allowed_accelerators` / `blocked_accelerators` 以及 `asset_variants`（按卡型组如 `blackwell` vs `default` 选择不同量化文件）。
  - 在 `storage.py` 新增两张静态参数化 SQL 表：
    - `media_custom_models`：`id`, `display_name`, `media_kind`（本期固定 `"image"`）, `family`, `primary_repo_id`, `primary_repo_file`, `primary_subdir`, `primary_filename`, `size_gib`, `supported_modes_json`, `defaults_json`（steps/cfg/sampler/scheduler/width/height/negative_prompt）, `min_gpu_tier`, `description`, `owner_id`, `created_at`, `updated_at`。自定义模型自动继承所属 `family` 的共享文本编码器与 VAE（如绑定 `anima` 自动复用 `qwen_3_06b_base` + `qwen_image_vae`；绑定 `minimax_h3_image` 自动复用 `Qwen3-VL-32B` + `minimax_h3_image_vae_fp16`；绑定 `sdxl` 为单 checkpoint）。
    - `media_custom_loras`：`id`, `display_name`, `family`, `repo_id`, `repo_file`, `filename`, `size_gib`, `default_strength`, `compatibility_note`, `owner_id`, `created_at`, `updated_at`。
  - **动态下发**：远端 ComfyUI Worker 不再依赖启动时 `_CFG['presets']` 写死全部模型；控制面在每次调用远端 Worker 时，将校验解析后的 `resolved_spec`（包含 `family`、本次卡型解析后的 `assets`、`loras` 与默认参数）随请求下发。Worker 校验所有 `subdir` 属于白名单（`checkpoints` / `diffusion_models` / `text_encoders` / `vae` / `loras`）、`filename` 满足严格安全正则且 `repo_id` 符合 HF 格式，再按需 `hf_hub_download` 并软链至 `ComfyUI/models/<subdir>/<filename>`。
- **替代方案与取舍**：
  - *方案 B：修改自定义模型后要求重启端点重新生成 Worker 脚本* —— 每次挂个 LoRA 都要关机重抢卡并重装 ComfyUI，体验极差，故否决。
  - *方案 C：允许用户粘贴任意 URL 下载权重* —— 引入 SSRF 与供应链风险；限定合法 Hugging Face `repo_id` + `.safetensors` 路径既安全又覆盖绝大多数开源社区模型。

### Decision 2: MiniMax H3-Image 原生 ComfyUI 工作流、LoRA 挂载与大权重显存/磁盘治理

- **方案**：
  - **工作流模板（纯原生节点，已核验 ComfyUI `v0.49.0` `comfy_extras/nodes_minimax_h3.py`）**：
    - `minimax_h3_image` 家族使用 `UNETLoader` + `CLIPLoader(type="minimax")` + `VAELoader` + `MiniMaxH3ImageConditioning`（同时输出 `positive` 与 24ch `LATENT`，画幅自动对齐 `CANVAS_MULTIPLE=32`）+ `ConditioningZeroOut`（作为 negative）+ `KSampler`（默认 6 步、CFG `1.0`、`euler` + `simple`）+ `VAEDecode` + `SaveImage`；多图参考编辑模式（`mode="edit"`，1–4 张参考图）为每张输入图生成 `LoadImage` 并注入 `MiniMaxH3ImageConditioning` 的 `images.image_1`..`images.image_4`（对应 `<Picture 1>`..`<Picture 4>`）。
    - **LoRA 挂载**：`sdxl` 家族在 `CheckpointLoaderSimple` 之后串联 `LoraLoader`（同时作用于 model 与 clip）；DiT 家族（`anima`、`qwen_image`、`minimax_h3_image`）在 `UNETLoader` 之后串联 `LoraLoaderModelOnly`，最多 4 个，强度区间 `[-2.0, 2.0]`。
  - **卡型自适应权重变体（已核验 `Comfy-Org/MiniMax-H3-Image` HF 文件清单）**：
    - `G4`（Blackwell 96 GiB）：`diffusion_models/minimax_h3_image_pruned_nvfp4.safetensors`（11.68 GiB）+ `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`（14.61 GiB）+ `vae/minimax_h3_image_vae_fp16.safetensors`（1.09 GiB），合计 27.38 GiB。
    - `A100` / `H100` / `L4`（非 Blackwell）：`diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors`（19.54 GiB）+ `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors`（25.28 GiB）+ `vae/minimax_h3_image_vae_fp16.safetensors`（1.09 GiB），合计 45.91 GiB，避开非 Blackwell 上 NVFP4 模拟降速。
    - `T4`（16 GiB VRAM）：在控制面预检阶段拦截 `minimax-h3-image` 请求（HTTP `422 ACCELERATOR_INCOMPATIBLE_WITH_MODEL`），避免 45+ GiB 下载后必然 OOM。
  - **显存启动参数与磁盘 LRU**：
    - `L4`（24 GiB）与 `A100`（40 GiB）在 ComfyUI `v0.49.0` 上优先使用 ComfyUI 原生 Dynamic VRAM（按需加 `--reserve-vram` 留出安全余量，不再给 40GB A100 硬塞 `--highvram` 导致 33B+32B 一起常驻 OOM；仅 `G4` 96GB / `H100` 80GB 视需要保留高显存模式）。
    - LRU 淘汰由固定 15 GiB 阈值升级为 `max(15.0 GiB, next_asset_size_gib + 2.0 GiB)`，并维护文件级引用追踪：优先淘汰非活跃模型的主 `diffusion_models`/`checkpoints` 与闲置 `loras`，仅在空间仍不足时才淘汰非当前请求所需的 `text_encoders`/`vae`，最大程度保护 25 GiB 共享 `Qwen3-VL-32B`（直接惠及二期图文热切）。
- **替代方案与取舍**：
  - *方案 B：加载第三方 GGUF / ComfyUI-Manager 自定义节点* —— 违反 `--disable-all-custom-nodes` 安全红线且增加冷启动脆弱性；`Comfy-Org` 官方量化 safetensors 已完全满足 `L4/A100/H100/G4`，故坚持纯净原生路线。

### Decision 3: 持久化异步生成任务队列与 Worker 进度/中断协议

- **方案**：
  - 新增 SQLite 表 `media_generation_tasks`：
    - 字段：`id`, `endpoint_id`, `owner_id`, `media_kind`（`"image"`，二期扩展 `"video"`）, `preset_id`, `mode`, `status`（`queued` / `downloading` / `running` / `uploading` / `succeeded` / `failed` / `cancelled`）, `progress_stage`, `progress_step`, `progress_total`, `progress_detail`, `request_json`（不含敏感字段，含参数与已选 LoRA）, `reference_files_json`（暂存的参考图对象键与 sha256）, `generation_id`（完成后关联 `image_generations.id`）, `error_code`, `error_message`, `created_at`, `started_at`, `updated_at`, `finished_at`。
  - **执行调度（单端点串行、控制面内异步 Task）**：
    - `EndpointManager` 为每个端点维护轻量 `asyncio.Queue` / 串行消费协程（确保单张 GPU 一次只跑一个重任务，避免并发下载爆盘或 ComfyUI 队列混乱），并在控制面启动时自动将遗留非终态任务置为 `failed`（`CONTROL_PLANE_RESTARTED`）。
    - 参考图在提交时先经校验并暂存于本地安全临时目录（或 `ArtifactObjectStore` 临时前缀），任务终态后清理。
  - **远端 Worker 非阻塞协议**：
    - Worker 新增轻量异步端点（均受 `WORKER_TOKEN` 保护，仅监听 `127.0.0.1`）：
      - `POST /jobs`：后台线程执行“下载权重 → 提交 ComfyUI `/prompt` → 轮询 ComfyUI `/history` 与实时采样步数（监听 ComfyUI 本地 WebSocket `127.0.0.1:8188/ws` 或 `/queue` 进度）”并立即返回 `worker_job_id`。
      - `GET /jobs/{worker_job_id}`：返回当前 `status`、`phase`（`downloading` / `running` / `succeeded` / `failed` / `cancelled`）、`current_file`、`progress_step`、`progress_total`、输出文件列表及 `seeds` / `timings`。
      - `POST /jobs/{worker_job_id}/cancel`：设置取消标志并向 `127.0.0.1:8188/interrupt` 发出中断请求。
    - 控制面消费协程每 1.5–2s 经 Provider 环回查询一次 `GET /jobs/{worker_job_id}` 并刷写 SQLite 进度，任务完成后经 `provider.download_file` 拉回成图、归档至 `ArtifactObjectStore` 与 `image_generations`，再更新任务为 `succeeded`。
  - **同步 API 向后兼容**：
    - 既有 `POST /api/v1/endpoints/{id}/images/generations` 与 `POST /api/v1/endpoints/{id}/images/edits` 保持 OpenAI 兼容返回格式，内部可复用同一解析/LoRA/多图校验与执行核心，确保外部 OpenAI SDK 客户端零破坏。
- **替代方案与取舍**：
  - *方案 B：前端直接保持 10 分钟长 HTTP 连接或开 SSE 直连远端* —— 违反纯环回零公网暴露架构，且浏览器刷新/网络抖动会直接丢任务；控制面持久化任务 + 短轮询（2s）实现简单、无代理超时风险、且完全复用现有鉴权体系。

### Decision 4: 多参考图上传与画廊复现元数据扩展

- **方案**：
  - `/api/v1/endpoints/{id}/images/edits` 与 `/api/v1/endpoints/{id}/studio/tasks`（multipart 表单）同时兼容单文件 `image` 与多文件 `images`（或重复 `image` 字段），上限 4 张，逐张执行 `validate_and_inspect_image_bytes`（<= 16 MiB、<= 4096px、拒绝 APNG/动图 WebP）。
  - `image_generations` 表通过幂等 `ALTER TABLE` 新增 `loras_json TEXT NOT NULL DEFAULT '[]'` 与 `reference_sha256s_json TEXT NOT NULL DEFAULT '[]'`（保留既有 `reference_sha256` 存首图摘要以完全兼容旧前端与测试）。

### Decision 5: 跨页面复用的可视化抢卡链编排组件

- **方案**：
  - 抽出共享 React 组件 `web/src/components/HuntingLadderEditor.tsx`，接收当前账号所属 Provider 宣称的可用 GPU 列表、是否可编辑（仅创建时或 `state === 'sleeping'` 时允许修改）及回调：
    - 支持添加可用卡型、删除任意档位、上移/下移调整顺序、逐档切换 `high_mem`（当平台支持高内存且非 `CPU` 时可用）。
    - 内置一键策略模板按钮：
      - **H3 / 大模型大卡**：`G4(HM) → H100(HM) → A100(HM) → L4(HM)`（自动按平台可用列表过滤）
      - **日常省钱画图**：`L4 → T4`
      - **均衡抢卡**：`L4 → A100(HM) → T4`
    - 集成蹲卡开关（`hunting_config.enabled`）、最大蹲卡时长（`max_duration_seconds`）与阶梯退避展示。
  - 在 `ImageStudioView.tsx` 顶部状态栏新增「抢卡策略 / 端点设置」抽屉（创建新画室端点或编辑休眠端点均走此组件，不再写死一键创建顺序），并在 `EndpointsView.tsx` 的创建与编辑弹窗中复用同一组件，同时修复编辑弹窗 `engine` 下拉列表补齐 `comfyui`。

### Decision 6: 二期视频工坊（MiniMax H3-Video）零返工预留

- `media_custom_models` / `media_custom_loras` / `media_generation_tasks` 均预置 `media_kind` 字段（默认 `'image'`），UI 模型选择器按 `media_kind` / `family` 分组预留视频分类槽位。
- `minimax-h3-image` 的共享编码器资产明确使用与 `Comfy-Org/MiniMax-H3` 一致的文件名与目录（`text_encoders/qwen3vl_32b_minimax_h3_*.safetensors`）并标记 `shared=True`，二期接入 `minimax-h3-video` 时同一张热卡可直接零重下复用 25 GiB 文本编码器。

## Risks / Trade-offs

- **[Risk] ComfyUI `v0.49.0` 中 MiniMax H3-Image 的节点参数名或 `CLIPLoader` `type` 枚举可能与社区文档存在细微出入** → Mitigation: 实现阶段首先在隔离开发机或测试中核对 `ComfyUI v0.49.0` 源码/官方模板中 H3 节点的确切 `class_type` 与输入字段，并将其纳入 `_validate_comfyui_nodes` 的按家族校验与单元测试。
- **[Risk] Colab 磁盘空间有限（常见 80–200 GiB），同时缓存 `Qwen3-VL-32B`（~25 GiB）+ H3-Image DiT（~21 GiB）+ 原有模型可能触发磁盘告急** → Mitigation: 升级 LRU 回收动态按 `next_asset_size + 2 GiB` 预留空间，先清非活跃 DiT/checkpoint 与闲置 LoRA、优先保留共享大编码器，并在空间确实不足时返回清晰 `INSUFFICIENT_REMOTE_DISK` 提示。
- **[Risk] 用户在自定义模型/LoRA 中填入私有 gated 仓库、错误家族或损坏文件导致远端下载失败** → Mitigation: 后端严格校验 HF `repo_id` 与 `.safetensors` 路径格式；远端下载与 ComfyUI 执行失败均经 `LogSanitizer` 脱敏后回写至 `media_generation_tasks.error_code` / `error_message` 并在前端清晰展示，不污染或崩溃热卡 Worker。
- **[Risk] 异步任务长耗时（如首次下载 45 GiB 约需 3–8 分钟）期间可能触发端点空闲自动休眠** → Mitigation: 异步任务处于 `downloading` / `running` / `uploading` 期间，控制面必须持有端点租约（或定期刷新 `last_invoked_at`），防止空闲回收器（idle reaper）在下载或采样中途误杀热卡。

## Migration Plan

1. **数据库幂等迁移**：在 `storage.py` 启动迁移中 `CREATE TABLE IF NOT EXISTS` 创建 `media_custom_models`、`media_custom_loras`、`media_generation_tasks`，并以 `PRAGMA table_info(image_generations)` 幂等追加 `loras_json` 与 `reference_sha256s_json` 列；对既有数据零破坏。
2. **向后兼容回滚**：旧版 `GET /api/v1/image-presets`、`POST /api/v1/endpoints/{id}/images/generations`、`POST /api/v1/endpoints/{id}/images/edits` 保持原有契约与响应结构；若需回滚只需切回旧版本，新增表与默认空数组列不影响旧查询。
3. **测试门禁**：所有新能力默认覆盖 `MockProvider` 零 CU 单测与 API 集成测试，在隔离开发机（`gpu-boats-dev`）通过 `ruff`、`ty`、`tach`、`pytest` 及前端 `npm run build` 后再进行受控单次真卡烟测。

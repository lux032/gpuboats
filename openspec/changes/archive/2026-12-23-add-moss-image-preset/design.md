# Design

## Context

See `proposal.md` for motivation and capability scope.

当前系统关键架构与约束（已从代码与 `ComfyUI@v0.49.0` 源码实测核验）：
- 媒体画室运行于单写控制面（`Granian --workers 1` + `aiosqlite` WAL）+ 远端纯环回无头 ComfyUI `v0.49.0`（强制 `--disable-all-custom-nodes`），所有业务逻辑经 `services.py` 暴露，模块依赖受 `tach.toml` 约束。
- 现有 `ImageFamily` / `MediaFamily` 枚举为 `("anima", "sdxl", "qwen_image", "minimax_h3_image")`，在 `image_presets.py`、`endpoints.py`、`models.py`、`services.py`、`storage.py`、前端 `web/src/lib/api.ts` 与 `ImageStudioView.tsx` 中保持同步；其中 SQLite `media_custom_models` 与 `media_custom_loras` 表带有硬编码 `CHECK(family IN ('anima','sdxl','qwen_image','minimax_h3_image'))` 约束。
- 核验 `Comfy-Org/ComfyUI@v0.49.0` 源码确认原生内置完整 MOSS-Image 支持：
  - `nodes.py:1021`：`CLIPLoader` 的 `type` 下拉选项已包含 `"moss_image"`。
  - `comfy/sd.py:2133`：`CLIPType.MOSS_IMAGE` + `TEModel.QWEN35_9B` 自动装配 `comfy.text_encoders.moss_image.MOSSImageTokenizer`。
  - `comfy_extras/nodes_flux.py`：`EmptyFlux2LatentImage(width, height, batch_size)` 生成 `[batch_size, 128, height // 16, width // 16]` 潜空间张量（宽高须为 `16` 的正整数倍）。
- 核验 `Comfy-Org/MOSS-Image`（Apache 2.0，公开无 gated）Hugging Face 文件清单与官方工作流 `templates/image_moss_image_t2i.json`：
  - `diffusion_models/moss_image_sft_int8_convrot.safetensors`（`5.04 GiB`）
  - `text_encoders/qwen3.5_9b_w4a8_gptq.safetensors`（`6.84 GiB`，与既有 `MINIMAX_H3_PROMPT_EXPANDER_ASSET` 文件名一致，跨模型可共享缓存）
  - `vae/flux2-vae_small.safetensors`（`0.23 GiB`）
  - 官方默认采样参数：`steps=25`、`cfg=2.5`、`sampler_name="er_sde"`、`scheduler="simple"`，且官方模板中 `SkipLayerGuidanceDiTSimple` 默认开关为 `False`（旁路直出）。

## Goals / Non-Goals

**Goals:**
- 在不引入任何第三方自定义节点的前提下，新增受控架构家族 `moss_image` 与内置预设 `moss-image-sft`，支持原生 1.5K–2K 人像生成（`txt2img`）与参考图重绘（`img2img`）。
- 保持原始提示词经 `CLIPLoader(type="moss_image")` 直接编码，避免默认经由对齐 LLM 扩写器拒绝或净化写实/写真提示词。
- 通过幂等 SQLite 表重建迁移升级既有数据库，使用户可在不重启热卡的前提下为 `moss_image` 家族注册自定义微调底模（如 `MOSS-Image Base` 或社区衍生）与 LoRA（如亚洲人像 LoRA）。
- 确保控制面工作流生成器（`image_presets.py`）与远端 Worker 内嵌渲染器（`endpoints.py`）对 `moss_image` 的节点图、画幅对齐和 LoRA 挂载保持严格一致。

**Non-Goals:**
- 本次变更不接入 `MOSSImageLayoutPrompt`（JSON/BBOX 排版）、`MOSSImageControl`（深度/色块控制）或 `TextEncodeMOSSImageEdit` + Edit LoRA 的独立 `edit` 模式（可作为后续增量扩展）。
- 本次变更不启用官方模板中的 `TextGenerateV2` LLM 提示词扩写节点，保持 `supports_expand_prompt=False`。
- 本次变更不新增 `Krea 2 Turbo`、`SDXL` 新预设或 2-Pass Hires Fix，也不修改 `Qwen-Image-2.1` 既有配置，聚焦单一职责快速验证 `MOSS-Image (SFT)` 实测效果。

## Decisions

### Decision 1: 选用 `int8_convrot` DiT + `w4a8_gptq` 文本编码器 + `flux2-vae_small` 作为默认内置权重

- **方案**：`moss-image-sft` 默认绑定 `Comfy-Org/MOSS-Image` 的：
  - `diffusion_models/moss_image_sft_int8_convrot.safetensors`（`5.04 GiB`，`shared=False`）
  - `text_encoders/qwen3.5_9b_w4a8_gptq.safetensors`（`6.84 GiB`，`shared=True`，附带经实测核验的 LFS SHA-256 `4cc6a154...`；在保留 `Comfy-Org/MOSS-Image` 独立仓库来源的前提下，与 `MINIMAX_H3_PROMPT_EXPANDER_ASSET` 通过内容哈希实现跨仓库远端缓存去重）
  - `vae/flux2-vae_small.safetensors`（`0.23 GiB`，`shared=True`）
  合计 `12.11 GiB`，`min_gpu_tier="L4"`，`t4_risky=True`，`blocked_accelerators=("CPU", "MPS")`（不硬封锁 `T4`，允许显存预警下尝试，但标示 `L4/A100/H100/G4` 推荐）。
- **别名映射**：`_PRESET_BY_REPO` 同时注册 `comfy-org/moss-image` 与 `openmoss-team/moss-image-sft` 指向 `moss-image-sft`。
- **替代方案与取舍**：
  - *方案 B：默认使用 `bf16` DiT（9.47 GiB）+ `bf16` 编码器（17.98 GiB，合计 27.7 GiB）* —— 导致 24GB `L4` 频繁 offload 且首次下载时间翻倍，违背轻量快速出图定位；Comfy-Org 官方模板自身亦默认 `int8_convrot` + `w4a8_gptq` + `flux2-vae_small`。若用户在 `G4` 96GB 上想跑 `bf16` 或 `MOSS-Image Base`，可直接通过自定义 `moss_image` 模型注册热切。

### Decision 2: `moss_image` 原生 ComfyUI 工作流图与画幅/提示词默认策略

- **方案**：
  - 定义常量 `MOSS_IMAGE_CLIP_TYPE = "moss_image"`、`MOSS_IMAGE_CANVAS_MULTIPLE = 16`。
  - 新增 `COMFYUI_FAMILY_REQUIRED_NODES["moss_image"]`：`UNETLoader`、`CLIPLoader`、`VAELoader`、`LoraLoaderModelOnly`、`CLIPTextEncode`、`EmptyFlux2LatentImage`、`KSampler`、`VAEDecode`、`SaveImage`（并将 `EmptyFlux2LatentImage` 加入 `COMFYUI_BASE_REQUIRED_NODES` 与远端 `_validate_comfyui_nodes()`；在 `CLIPLoader` `type` 自检元组中追加 `'moss_image'`）。
  - 工作流结构（`image_presets.py` 与 `endpoints.py` 双端对齐）：
    - 加载：`UNETLoader(weight_dtype="default")` → 串联 0..4 个 `LoraLoaderModelOnly`；`CLIPLoader(type="moss_image", device="default")`；`VAELoader`。
    - 提示词编码：正向与负向均直连 `CLIPTextEncode`（不插 `TextGenerateV2`）。预设默认负向提示词为干净质量项 `"worst quality, low quality, bad anatomy, watermark, jpeg artifacts"`（**显式不包含 `nsfw`**，避免拦截写真/人像意图）。
    - 潜空间与画幅对齐：将请求 `width` / `height` 通过 `_align_multiple(..., 16)` 对齐至 `16` 的正整数倍（`aw`, `ah`）；`txt2img` 使用 `EmptyFlux2LatentImage(width=aw, height=ah, batch_size=batch)`；`img2img` 使用 `LoadImage` → `ImageScale(width=aw, height=ah, upscale_method="lanczos", crop="center")` → `VAEEncode` → `RepeatLatentBatch`。
    - 采样与解码：`KSampler`（默认 `steps=25`、`cfg=2.5`、`sampler_name="er_sde"`、`scheduler="simple"`）；控制面与远端 Worker 均在对齐后像素面积 `aw * ah > 4_200_000` 时自动切 `VAEDecodeTiled`，否则 `VAEDecode` → `SaveImage`。
  - 默认分辨率与推荐档位：默认竖版人像 **`1024x1536`**（1.57MP，处于官方 1M–2M 甜点区）；`recommended_sizes=("1024x1536", "1344x1792", "1536x2048", "1536x1536", "2048x2048", "1536x1024")`，完整覆盖 1.5K 至原生 2K。
- **替代方案与取舍**：
  - *方案 B：强制接入 `SkipLayerGuidanceDiTSimple`（layer 22）* —— 官方 `image_moss_image_t2i.json` 模板默认将其置为旁路（`False`），且额外增加节点依赖与采样耗时，首版保持与官方默认一致的简洁链路更稳定。
  - *方案 C：沿用 `EmptySD3LatentImage`* —— `flux2-vae_small` 采用 128 通道 16x 潜空间，与 SD3 的 16 通道 8x 不兼容，必然触发形状错误，故必须使用 `EmptyFlux2LatentImage`。

### Decision 3: SQLite `media_custom_models` 与 `media_custom_loras` 幂等 `CHECK` 迁移

- **方案**：
  - 更新 `storage.py` 初始建表 DDL，使两表的 `family` 约束包含 `'moss_image'`：`CHECK(family IN ('anima','sdxl','qwen_image','minimax_h3_image','moss_image'))`。
  - 在 `Storage.initialize()` 中、紧接 `media_custom_loras` 既有列升级（`source_type`/`source_url`/`object_key`/`sha256`）之后，先查询 `sqlite_master` 检查两表建表 SQL 是否包含 `'moss_image'`（读取后显式 `await cur.close()`）；若任一或两表缺失，则将所需表重建 SQL 合并为**单次显式事务（`BEGIN ... COMMIT`）**，将 `PRAGMA foreign_keys=OFF` 纳入受保护 `try` 块，并在 `finally` 中以不可中断的 `asyncio.shield` 循环完成回滚与 `PRAGMA foreign_keys=ON` 恢复。
- **替代方案与取舍**：
  - *方案 B：只改新库建表 DDL 不迁旧库* —— 任何已有 SQLite 数据库在注册 `moss_image` 自定义模型或 LoRA 时都会触发 `sqlite3.IntegrityError: CHECK constraint failed`，并被 `services.py` 误译为 HTTP `409 ALREADY_EXISTS`，故必须做幂等表重建迁移。
  - *方案 C：完全移除 SQLite 层 `CHECK` 约束* —— 保留数据库层受控枚举校验与既有 `storage.py` 安全风格一致，防止脏数据绕过应用层入库。

### Decision 4: 前端画室展示与自定义资产注册集成

- **方案**：
  - `web/src/lib/api.ts`：`MediaFamily` 联合类型追加 `'moss_image'`。
  - `web/src/components/ImageStudioView.tsx`：`MEDIA_FAMILY_OPTIONS` 追加 `{ id: 'moss_image', label: 'MOSS-Image (DiT)' }`；画廊筛选器中 `classic` 保持对非 H3 模型的既有归类逻辑（不破坏现有过滤语义）。
  - `web/src/components/ModelBrandLogo.tsx`：`resolveLogoKeyForModelId` 在既有 `openmoss` 匹配规则中补充 `lower.includes('moss-image') || lower.includes('moss_image')`，直接复用项目已有的 `openmoss.webp` 品牌图标。

## Risks / Trade-offs

- **[Risk] `flux2-vae_small.safetensors` 与 `moss_image_sft_int8_convrot.safetensors` 在 `T4`（16 GiB VRAM）上跑 2K（`1536x2048` / `2048x2048`）可能显存吃紧或显著降速** → Mitigation: 标记 `min_gpu_tier="L4"` 与 `t4_risky=True`，在目录 API 与前端展示 T4 风险提示；默认分辨率设为 `1024x1536`（1.57MP），且超 `4.2MP` 自动启用 `VAEDecodeTiled`。
- **[Risk] 既有已预热的旧版远端 ComfyUI Worker 进程脚本中尚未包含 `moss_image` 渲染分支** → Mitigation: 当新版本控制面启动新热卡时会下发新版 Worker 脚本；若连接历史残留热卡，控制面重启或重新唤醒端点即可生效，且预检与 Worker 均会清晰返回未知家族错误而不会静默跑出错误潜空间。
- **[Risk] 远端 `Comfy-Org/MOSS-Image` 权重下载体积约 `12.11 GiB`，叠加既有模型可能触发磁盘空间不足** → Mitigation: 复用现有动态 LRU 磁盘回收机制（`max(15 GiB, next_asset_size + 2 GiB)`），并将 `qwen3.5_9b_w4a8_gptq.safetensors` 与 `flux2-vae_small.safetensors` 标记为 `shared=True` 优先保留，避免重复拉取。
- **[Risk] SQLite 表重建迁移在异常中断时需保证原子性** → Mitigation: 严格遵循 `storage.py` 现有 `try / except BaseException: ROLLBACK / finally: PRAGMA foreign_keys=ON` 模板，并编写旧 schema 升级迁移单元测试验证数据零丢失及新 `moss_image` 记录可正常写入。

## Migration Plan

1. **数据库幂等升级**：控制面重启执行 `Storage.initialize()` 时自动检测并迁移 `media_custom_models` 与 `media_custom_loras` 的 `CHECK` 约束；新库直接创建最新 schema。
2. **向后兼容回滚**：新增预设 `moss-image-sft` 与 `moss_image` 家族不影响既有 5 款预设及历史画廊记录；若需回滚代码版本，仅需确保未依赖新增的 `moss_image` 自定义模型/LoRA 记录即可平滑回退。
3. **验证门禁**：在隔离开发机（`gpu-boats-dev`）运行 `uv run ruff check src tests`、`uv run ty check src tests`、`uv run tach check`、`uv run deptry src`、`uv run pytest -v` 及前端 `npm run build`，随后按用户要求执行 `/codex-review` 独立只读审查。

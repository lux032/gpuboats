# Tasks

## 1. 预设目录与原生 ComfyUI 工作流（`image_presets.py`）

- [x] 1.1 在 `src/gpu_boats/image_presets.py` 中将 `moss_image` 加入 `ImageFamily`、`SUPPORTED_MEDIA_FAMILIES`、`COMFYUI_BASE_REQUIRED_NODES`（追加 `EmptyFlux2LatentImage`）与 `COMFYUI_FAMILY_REQUIRED_NODES["moss_image"]`，定义 `MOSS_IMAGE_CLIP_TYPE = "moss_image"`、`MOSS_IMAGE_CANVAS_MULTIPLE = 16`、共享资产 `_MOSS_IMAGE_SHARED_ASSETS`（`qwen3.5_9b_w4a8_gptq.safetensors` 与 `flux2-vae_small.safetensors`）及内置预设 `moss-image-sft`（含仓库别名映射），并更新 `family_shared_assets` 与 `build_custom_model_preset`，运行 `uv run pytest tests/test_image_presets.py -v` 验证目录序列化与自定义模型资产继承测试通过。
- [x] 1.2 在 `src/gpu_boats/image_presets.py` 的 `build_comfyui_api_workflow` 中实现 `moss_image` 分支（`UNETLoader` + `CLIPLoader(type="moss_image")` + `VAELoader` + `LoraLoaderModelOnly` + 直连 `CLIPTextEncode` 不含 `nsfw` 负向词 + 按 16 像素对齐的 `EmptyFlux2LatentImage` / `img2img` `ImageScale`→`VAEEncode`→`RepeatLatentBatch` + `KSampler`），并在 `tests/test_image_presets.py` 中新增 `txt2img`、`img2img`、16 像素对齐、LoRA 挂载及拒绝 `edit` 模式的单元测试并验证通过。

## 2. 远端无头 ComfyUI Worker 同步与自检（`endpoints.py`）

- [x] 2.1 更新 `src/gpu_boats/endpoints.py` 中远端 Worker 启动校验 `_validate_comfyui_nodes`（校验 `EmptyFlux2LatentImage` 节点与 `CLIPLoader` 的 `'moss_image'` 类型）以及内嵌 `_build_graph` 渲染逻辑（与 `image_presets.py` 保持一致的 `moss_image` 16 像素画幅对齐、`EmptyFlux2LatentImage`、`img2img` 链路、`LoraLoaderModelOnly` 及 `> 4.2MP` 自动切换 `VAEDecodeTiled`），在 `tests/test_image_worker.py` 中补充 `moss_image` 节点校验与工作流渲染测试并验证通过。

## 3. 模型校验、服务层与 SQLite 幂等迁移（`models.py`、`services.py`、`storage.py`）

- [x] 3.1 在 `src/gpu_boats/models.py` 中将 `moss_image` 加入 `MediaFamily` 与 `_FAMILY_ALLOWED_MODES`（允许 `txt2img`、`img2img`），并在 `src/gpu_boats/services.py` 中为 `moss_image` 设置默认 `min_gpu_tier="L4"` 与模式解析，在 `tests/test_models_media_studio.py` 补充 `moss_image` 合法/非法模式与自定义注册模型校验测试并验证通过。
- [x] 3.2 在 `src/gpu_boats/storage.py` 中更新 `media_custom_models` 与 `media_custom_loras` 建表 `CHECK` 约束以包含 `'moss_image'`，并在 `Storage.initialize()` 中实现两表的幂等表重建迁移（显式关闭 `sqlite_master` 游标、完整保留包含 `source_type`/`source_url`/`object_key`/`sha256` 在内的全部既有数据列与原子回滚保护），在 `tests/test_storage_media_studio.py` 中新增旧 schema 升级迁移与 `moss_image` 自定义模型/LoRA 读写单测并验证通过。
- [x] 3.3 在 `tests/test_api_media_studio.py` 中补充 `GET /api/v1/media-studio/models`、`GET /api/v1/image-presets` 返回 `moss-image-sft`、注册 `moss_image` 自定义模型/LoRA 以及在 `MockProvider` 下执行 `moss-image-sft` 生成与拦截 `edit` 模式的 API 集成测试并验证通过。

## 4. 前端媒体画室集成（`web/`）

- [x] 4.1 更新 `web/src/lib/api.ts`（`MediaFamily` 追加 `'moss_image'`）、`web/src/components/ImageStudioView.tsx`（`MEDIA_FAMILY_OPTIONS` 追加 `MOSS-Image (DiT)`）与 `web/src/components/ModelBrandLogo.tsx`（将 `moss-image` / `moss_image` 映射至 `openmoss` 品牌图标），并在 `web/` 下运行 `npm run build` 验证 TypeScript 类型检查与生产构建零错误。

## 5. 全链路门禁验证与独立 Code Review

- [x] 5.1 在隔离开发机（`gpu-boats-dev`）执行全套后端与架构质量门禁（`uv run ruff check src tests`、`uv run ty check src tests`、`uv run tach check`、`uv run deptry src`、`uv run pytest -v`），确认全部通过且零新增告警。
- [x] 5.2 按工程契约运行 `/codex-review` 对本变更全部改动执行独立只读审查，逐条核实并修复所有 P0/P1/有效 P2 发现后重跑质量门禁确认全绿。

## Workflow follow-up

- 待真卡烟测（`L4` / `G4` 上实测 `moss-image-sft` 原生 2K 真实人像效果）与 `/codex-review` 全部通过后，归档 `add-moss-image-preset` 变更（`/openspec-archive-change`）。

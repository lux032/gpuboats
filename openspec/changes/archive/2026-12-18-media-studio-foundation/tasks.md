# Tasks

## 1. 声明式模型目录、MiniMax H3-Image 预设与卡型自适应解析

- [x] 1.1 核验 ComfyUI `v0.49.0` 中 MiniMax H3-Image 的精确原生节点签名（`UNETLoader`、`CLIPLoader` `type` 枚举、`VAELoader`、Latent 节点、`ReferenceLatent`、`LoraLoader`、`LoraLoaderModelOnly`），并在 `src/gpu_boats/image_presets.py` 中记录已核验常量；通过单元测试断言生成的工作流 JSON 节点类型与连线结构合法
- [x] 1.2 重构 `src/gpu_boats/image_presets.py`：引入 `media_kind`、按 `active_accelerator` 解析权重变体的纯函数（Blackwell `G4` vs 非 Blackwell `A100`/`H100`/`L4` + `T4` 阻断标记），新增 `minimax-h3-image` 预设（6 步蒸馏、`txt2img` + 最多 4 图 `edit`、共享 `Qwen3-VL-32B` 文本编码器），并扩展 `build_comfyui_api_workflow` 支持多参考图 `ReferenceLatent` 链与 LoRA 挂载；运行 `tests/test_image_presets.py` 新增单测验证全家族与变体解析通过

## 2. 自定义模型/LoRA 与异步生成任务的 SQLite 持久化

- [x] 2.1 在 `src/gpu_boats/models.py` 中新增自定义模型/LoRA 的 Pydantic 请求与响应模型（含 HF `repo_id`、`.safetensors` 路径防穿越、家族白名单、`loras` 上限 4 个与强度 `[-2.0, 2.0]` 校验）及 `MediaGenerationTaskRecord` 模型；补充 `tests/test_models_media_studio.py` 覆盖所有合法与非法边界并通过
- [x] 2.2 在 `src/gpu_boats/storage.py` 中新增 `media_custom_models`、`media_custom_loras`、`media_generation_tasks` 三张静态参数化 SQL 表与幂等迁移，为 `image_generations` 幂等追加 `loras_json` 与 `reference_sha256s_json` 列，遵守 `fetchone/fetchall` 后先 `await cur.close()` 再 `commit()` 规范；补充 `tests/test_storage_media_studio.py` 验证 CRUD、重启孤儿任务收敛与旧库升级幂等性通过

## 3. 远端 ComfyUI Worker 动态下发、异步进度与大权重磁盘/显存治理

- [x] 3.1 升级 `src/gpu_boats/endpoints.py` 中的 `_build_comfyui_worker_script`：支持请求级动态传入已校验模型/LoRA 资产清单与多参考图，新增 `POST /jobs`、`GET /jobs/{job_id}`（上报 `downloading`/`running` 及采样步数）、`POST /jobs/{job_id}/cancel`（转发 ComfyUI `/interrupt`）；更新 `_comfyui_vram_flags` 避免 40GB A100 硬启用 `--highvram`，并升级磁盘 LRU 按 `max(15 GiB, next_asset + 2 GiB)` 淘汰闲置 DiT/LoRA 同时保护共享大编码器；更新 `tests/test_image_worker.py` 验证动态资产白名单、LRU 保留共享编码器与异步进度/取消行为通过
- [x] 3.2 在 `src/gpu_boats/endpoints.py` 的 `EndpointManager` 中实现每端点串行异步任务消费器（含长耗时下载/采样期间租约保活防空闲误休眠、`mock` 模式确定性异步进度模拟、排队取消与运行中中断、启动时收敛遗留非终态任务）及 `T4` 运行 `minimax-h3-image` 预检拦截；新增 `tests/test_media_async_tasks.py` 验证全生命周期与错误收敛通过

## 4. Service 层与 REST API 契约（模型/LoRA CRUD、多图编辑、异步任务）

- [x] 4.1 在 `src/gpu_boats/services.py` 与 `src/gpu_boats/api.py` 中统一经 Service 层新增 `/api/v1/media-studio/models`（GET/POST/DELETE）、`/api/v1/media-studio/loras`（GET/POST/DELETE）、`/api/v1/endpoints/{id}/studio/tasks`（POST 支持 JSON 与多图 multipart）、`/api/v1/media-studio/tasks`（GET 列表/详情）与 `/api/v1/media-studio/tasks/{task_id}/cancel`（POST），同时扩展既有 `GET /api/v1/image-presets` 返回合并目录及 `POST /api/v1/endpoints/{id}/images/generations|edits` 支持多图与 `loras`；新增 `tests/test_api_media_studio.py` 验证鉴权、422/409/503 错误码与 OpenAI 向后兼容全部通过
- [x] 4.2 更新 `docs/guide/07-image-studio-gpu-hunting.md` 与相关中文使用文档，补充手动抢卡链编排、MiniMax H3-Image 卡型建议（`G4`/`H100`/`A100`/`L4(HM)`）、自定义 HF 模型/LoRA 注册及异步任务接口说明；确认文档中的接口路径与 curl 示例与代码完全一致

## 5. 前端可视化抢卡链编排与 Media Studio 画室升级

- [x] 5.1 新建共享组件 `web/src/components/HuntingLadderEditor.tsx`（支持按平台可用 GPU 增删档位、上移/下移排序、逐档开关 `high_mem`、禁用 `CPU` 高内存、一键套用「H3/大模型大卡」「日常省钱画图」「均衡抢卡」策略模板、蹲卡参数配置及非休眠态只读锁定），并将其接入 `web/src/components/ImageStudioView.tsx`（创建与编辑画室端点抽屉，取消硬编码顺序）及 `web/src/components/EndpointsView.tsx`（修复编辑弹窗补齐 `comfyui` 引擎选项）；通过 `npm run build` 类型与构建校验
- [x] 5.2 升级 `web/src/lib/api.ts`、`web/src/lib/i18n.ts` 与 `web/src/components/ImageStudioView.tsx`：接入统一模型目录与自定义模型/LoRA 管理抽屉、模型卡型兼容性徽章与 `T4` 预警、多参考图（1–4 张）上传与预览、LoRA 选择与强度滑块、异步任务进度队列条（刷新不丢状态 + 取消按钮）及画廊复刻 LoRA/参考图元信息；通过 `npm run build` 并在浏览器验证画室交互链路无控制台报错

## 6. 全量质量门禁与集成验收

- [x] 6.1 在隔离开发机运行全套质量门禁 `uv run ruff check src tests`、`uv run ty check src tests`、`uv run tach check`、`uv run pytest -v` 与前端 `npm run build`，确保 0 错误、既有测试零回归
- [x] 6.2 使用独立第二模型对本变更执行只读 Code Review 并逐项核实修复所有 P0/P1 发现后完成端到端验收

## Workflow follow-up

- 待全部任务与独立 Review 验收通过后，执行 `openspec archive media-studio-foundation` 归档第一期变更。
- 归档完成后启动第二期 OpenSpec change（如 `media-studio-video-h3`），复用本期异步任务队列、动态模型/LoRA 注册表与共享 `Qwen3-VL-32B` 编码器接入 MiniMax H3-Video（T2V / 首尾帧 FL2VA / 4-8 步 Turbo LoRA / MP4 流式画廊）。

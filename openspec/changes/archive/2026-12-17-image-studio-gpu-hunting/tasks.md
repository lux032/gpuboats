# Tasks（实施任务清单）

## 1. 数据模型、预置模型注册表与 SQLite 迁移

- [x] 1.1 创建 `src/gpu_boats/image_presets.py`，定义 4 款预置生图模型（`wai-anima`、`anima-turbo`、`wai-illustrious`、`qwen-image-2.1`）的 HF 权重来源、支持模式（`txt2img`、`img2img`、`edit`）、默认采样器/步数/CFG/尺寸、各 GPU 显存估算与 ComfyUI API 工作流构建函数；在 `tests/test_image_presets.py` 中通过单元测试验证工作流渲染与非法模式拦截。
- [x] 1.2 扩展 `src/gpu_boats/models.py`，新增 `EndpointCapability` `"image"`、`EndpointEngine` `"comfyui"`、`EndpointState` `"hunting"`、`EndpointPauseReason` `"hunt_timeout"`、`AcceleratorTierSpec` / `HuntingConfig` 防风控校验（含禁止 CPU 启用 `high_mem=True`）、`active_accelerator` / `active_high_mem` / 蹲卡进度字段以及生图与画廊 Schema；在 `tests/test_models_image_hunting.py` 中验证边界校验逻辑。
- [x] 1.3 在 `src/gpu_boats/storage.py` 中实现 `model_endpoints` 新增列与 `image_generations` 表的幂等启动迁移（严格遵循静态参数化 SQL 与 `commit` 前显式 `await cur.close()`），并补齐蹲卡状态更新与画廊 CRUD 查询；在 `tests/test_storage_image_hunting.py` 中验证新库与既有旧库升级兼容及读写行为。

## 2. 单账号显卡回退抢占与后台蹲卡引擎

- [x] 2.1 更新 `ComputeProvider.create_runtime`（`src/gpu_boats/providers/base.py`）、`ColabProvider.create_runtime`（`src/gpu_boats/providers/colab.py`）与 `MockProvider`（`src/gpu_boats/providers/mock.py`），支持 `high_mem: bool = False` 与 `fast_fail: bool = False`（Colab GPU 档位传 `--high-mem` 并在 `fast_fail` 时注入 `COLAB_CLI_ASSIGN_RETRIES=0`，Mock 支持按档位模拟缺卡）；在 `tests/test_colab_high_mem.py` 中完成单元测试验证。
- [x] 2.2 在 `src/gpu_boats/endpoints.py` 中实现单账号有序回退链、按预算自动跳过超额档位、带防风控冷却与退避的后台 `hunting` 循环、`sleep()` 零 CU 取消、非瞬态错误快速中止、Kill Switch/预算中断、断线自愈复用回退链以及基于 `active_accelerator` 的精准 CU 计费；在 `tests/test_gpu_hunting.py` 中用 Mock 验证全部状态机路径。
- [x] 2.3 更新 `src/gpu_boats/api.py`、`src/gpu_boats/services.py` 与 `src/gpu_boats/cli.py`，在端点创建、`PATCH`（拦截 `hunting` 等非休眠态修改运行时参数）、`wake`/`sleep` 及 CLI 展示中完整支持 `accelerator_fallback`、`hunting_config`、`active_accelerator` 与实时蹲卡进度；在 `tests/test_api_gpu_hunting.py` 中验证 API 与 CLI 契约。

## 3. 预检兼容与无头 ComfyUI 生图服务

- [x] 3.1 更新 `src/gpu_boats/estimator.py`，放开 `capability="image"` 预检、为 `engine="auto"` 自动路由至 `"comfyui"`、评估 4 款预置模型在 `T4`/`L4`/`A100` 下的显存与低显存风险（`qwen-image-2.1` 在 `T4` 标为 `risky`），同时保留对不匹配仓库类型的 `CAPABILITY_MODEL_MISMATCH` 硬拦截；在 `tests/test_preflight_image.py` 中验证预检逻辑。
- [x] 3.2 在 `src/gpu_boats/endpoints.py` 中实现远端纯环回（`127.0.0.1`）无头 ComfyUI 引导、按 `active_accelerator` 切换显存参数（`--lowvram`/`--normalvram`/`--highvram`）、按需懒下载与剩余磁盘 `< 15 GiB` 时 LRU 清理、`/healthz` 进度上报及 `/v1/image/generate` 执行逻辑（并在 `MockProvider` 中支持零 CU 确定性合成 PNG）；在 `tests/test_image_worker.py` 中验证脚本生成、启动失败 fail-closed 清理及模拟全链路出图。
- [x] 3.3 实现 `EndpointManager.invoke_image_generation` 与 `invoke_image_edit`（图片魔数/体积/分辨率校验、经 `provider.upload_file`/`download_file` 文件通道传输、SHA-256 校验与 `ArtifactObjectStore` + SQLite `image_generations` 持久化），并在 `src/gpu_boats/api.py` 与 `src/gpu_boats/services.py` 中接入 `/api/v1/endpoints/{id}/images/generations`、`/api/v1/endpoints/{id}/images/edits`、`/api/v1/image-presets` 及 `/api/v1/image-studio/generations*` 路由；在 `tests/test_api_image_studio.py` 中验证 OpenAI 兼容格式、非法上传拦截、`503 ENDPOINT_HUNTING` 及停机后画廊读取与删除。

## 4. 原生 React 极简画室与抢卡界面

- [x] 4.1 扩展 `web/src/components/EndpointsView.tsx`，支持创建/编辑 `capability="image"` 端点、配置有序 `accelerator_fallback` 档位（含 Colab `--high-mem` 开关）与 `hunting_config`，并实时展示 `hunting` 子状态、实际获取卡型 `active_accelerator` 徽章以及取消蹲卡/休眠按钮；在 `web/` 下执行 `npm run build` 验证类型与构建通过。
- [x] 4.2 新增 `web/src/components/ImageStudioView.tsx` 并在 `web/src/App.tsx` 接入导航：实现顶部抢卡/保活状态条、中部永久画廊（灯箱查看 + 一键复刻参数 + 设为底图 + 下载/删除）、底部极简提示词输入区（4 款模型预设切换、比例/批次、参考图拖拽上传与 `denoise`/指令修图切换、折叠式高级参数区）；执行 `cd web && npm run build` 并在本地 `mock` 模式下通过浏览器完成界面联调验证。

## 5. 全链路集成验证与质量门禁

- [x] 5.1 在隔离开发环境运行完整后端质量门禁（`uv run ruff check src tests`、`uv run ty check src tests`、`uv run pytest -v` 及 `tach` 检查），确认新增与既有测试全部 0 报错通过。
- [x] 5.2 在 `mock` 模式下执行极简画室与 OpenAI 图片 API 的端到端冒烟验证（抢卡 -> 就绪 -> 文生图 -> 热切模型 -> 图生图/指令修图 -> 休眠停机 -> 验证画廊持久可读），并在 `docs/guide/` 中补充中文使用手册。

## Workflow follow-up

- 代码实现完成后，使用独立第二模型（如 Codex Review）执行只读代码审查并核实修复所有 P0/P1 发现。
- 完成验收后归档 `image-studio-gpu-hunting` OpenSpec 变更。

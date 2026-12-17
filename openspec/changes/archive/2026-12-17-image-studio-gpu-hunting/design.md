# 技术设计文档：极简生图画室与单账号 GPU 抢占蹲卡

## Context（背景与约束）

变更动机与范围见 `proposal.md`。

当前代码库的关键架构约束与可复用基建：
- **控制面**：单写进程 FastAPI（`0.168.x`）+ Granian（`--workers 1` + `flock`）+ `aiosqlite` WAL（`src/gpu_boats/storage.py`）。所有 `SELECT`/`RETURNING` 游标必须在 `await conn.commit()` 之前显式 `await cur.close()`，且严禁 f-string 拼 SQL。
- **Colab Provider（`src/gpu_boats/providers/colab.py`）**：封装 `google-colab-cli 0.8.1`，采用双目录隔离（持久化 `$HOME` 存 `sessions.json` + `/dev/shm` tmpfs 加密 keyring）。当前 `create_runtime()` 仅接受 `accelerator: str`，尚未支持 `--high-mem`，也未在切档试探时关闭 CLI 内部重试。
- **端点管理器（`src/gpu_boats/endpoints.py`）**：已具备远端纯环回（`127.0.0.1`）Worker、Vault 持久化 `WORKER_TOKEN`、`scale_to_zero` / `always_on` 生命周期、保活探测、墙钟 CU 计费、日/月预算熔断、Kill Switch 与有限次断线自愈。当前 `_wake_unlocked()` 每次唤醒仅尝试单一 `ep.accelerator`，且 `_invoke_remote_json()` 限制单次 JSON 响应最大 `16 MiB`。
- **对象存储（`src/gpu_boats/object_store.py`）**：已提供统一 `put_bytes / get_bytes / delete`，支持本地 `0600` 文件系统与 S3 / Cloudflare R2（`s3v4`，强制 HTTPS）。
- **前端控制台（`web/src/`）**：React 19 + Vite 8 + Tailwind CSS v4 + 现有鉴权/CSRF/SSE 机制。
- **安全红线（`AGENTS.md`、`SECURITY.md`）**：禁止 `shell=True`、禁止公网隧道或 `0.0.0.0` 远端监听、日志先脱敏再落盘、凭证仅存 Vault、自动化测试默认走零 CU `MockProvider`。

## Goals / Non-Goals（目标与非目标）

**目标：**
- 将端点唤醒升级为支持单账号有序 GPU 回退链（如 `L4 -> A100 (high_mem) -> T4`）与可取消、带防风控限速的后台 `hunting`（蹲卡）状态。
- 将实际抢到的卡型（`active_accelerator`、`active_high_mem`）与用户偏好卡型解耦，确保 CU 计费、显存策略和界面展示与真实机器完全一致。
- 在 `capability = "image"` 端点上通过远端纯环回无头 ComfyUI Worker 提供文生图（`txt2img`）、经典图生图（`img2img`）与指令式修图（`edit`），彻底隐藏节点图且不开公网隧道。
- 在同一张抢到的 GPU 上实现 4 款预置模型（`WAI-ANIMA`、`Anima-Turbo`、`WAI-Illustrious v17`、`Qwen-Image-2.1`）的按需懒下载与显存热切换，换模型不丢卡。
- 将每张成图及其完整复现参数（Prompt、Negative Prompt、模型、Seed、尺寸、Denoise、参考图记录）持久化到 `ArtifactObjectStore` + SQLite，停机后永久可查可复刻。
- 提供 OpenAI 兼容图片 API（`/images/generations`、`/images/edits`）和控制台原生 **Image Studio（极简画室）**。

**非目标：**
- 跨账号或跨平台抢卡池（留待单账号版本跑稳后再扩展）。
- 外部 LLM 驱动的中文自动转英文/Danbooru 提示词润色（用户明确推迟至后续版本）。
- 允许用户上传任意 ComfyUI 节点 JSON 或运行时安装任意第三方 Custom Nodes（出于安全与稳定性边界，本期仅开放固化模板）。
- 通过 Cloudflare Tunnel 或公网端口暴露原生 ComfyUI 网页界面。

## Decisions（核心技术决策）

### 1. 单账号多档回退链与后台 `hunting` 状态

- **数据模型扩展（`ModelEndpointRecord` 与 SQLite `model_endpoints` 表）**：
  - 保持单 `account_id` 绑定，完整复用现有 `atomic_try_start_endpoint_wake` 的单账号预算与并发上限原子锁。
  - 保留 `accelerator` 作为主首选卡型以向后兼容，并新增以下可选字段：
    - `accelerator_fallback: list[dict[str, Any]]`（JSON 存储）：有序候选列表，每项为 `{"accelerator": "L4"|"A100"|"T4"|..., "high_mem": bool}`。为空时退化为 `[{"accelerator": ep.accelerator, "high_mem": False}]`。
    - `hunting_config: dict[str, Any]`（JSON 存储）：`{"enabled": bool, "inter_tier_cooldown_seconds": int（默认 5，范围 3~60）, "round_backoff_seconds": list[int]（默认 [60, 120, 180]，每项 >= 60）, "max_duration_seconds": int（默认 1800，范围 60~14400）}`。
    - `active_accelerator: str | None` 与 `active_high_mem: bool = False`：成功抢到卡时写入，休眠时清空；所有 CU 计费（`_rate_for_accelerator`）与远端 Worker 显存档位均读取 `active_accelerator or accelerator`。
    - `hunting_started_at: int | None`、`hunting_attempts: int = 0`、`next_hunt_at: int | None`、`hunting_status_detail: str | None`：通过接口、CLI 与 SSE 实时展示蹲卡进度（例如“第 2 轮 · 正在尝试 A100 --high-mem”）。
  - `EndpointState` 枚举新增 `"hunting"`；`EndpointPauseReason` 新增 `"hunt_timeout"`。
- **Colab CLI 高内存与快速切档（`src/gpu_boats/providers/colab.py`）**：
  - 为 `ComputeProvider.create_runtime()` 增加可选关键字参数 `high_mem: bool = False` 与 `fast_fail: bool = False`（其他不支持高内存参数的 Provider 保持安全忽略）。
  - 在 `ColabProvider.create_runtime()` 中：当 `high_mem=True` 且为 GPU 卡型（`T4`/`L4`/`G4`/`A100`/`H100`）时追加 `"--high-mem"`；当 `fast_fail=True` 时在子进程环境中注入 `COLAB_CLI_ASSIGN_RETRIES=0`，确保单档缺卡立即返回以平滑切换下一档。
- **防风控蹲卡循环（`EndpointManager`）**：
  - 唤醒流程：
    1. 先执行现有前置校验（Kill Switch、账号状态、日/月预算、容量上限）。启动预算预检按回退链中**最便宜的可用档位**校验，避免“剩余预算够开 T4 却被 A100 起步价拦死”；真正尝试每一档前，若该档 2 分钟起步 CU 超出当日剩余预算，则直接跳过该档。
    2. 按顺序逐档尝试，失败档位之间强制等待 `inter_tier_cooldown_seconds`（默认 5 秒）。
    3. 任一档位成功即立刻落库 `provider_runtime_id`、`session_name`、`active_accelerator`、`active_high_mem`，进入 `warming -> warm` 并推送 `endpoint.state_changed` 通知。
    4. 若整轮所有档位均因瞬态缺卡失败且 `hunting_config.enabled=true`，将端点置为 `state="hunting"`，释放唤醒锁，并在后台启动有界蹲卡任务按 `round_backoff_seconds`（`60s -> 120s -> 180s`）低频轮询，直至抢到卡、超时（`max_duration_seconds`）或被取消。
    5. 处于 `hunting` 状态时调用 `POST /api/v1/endpoints/{id}/sleep`，立刻取消后台蹲卡任务并回到 `sleeping`（`pause_reason="manual"`），计费严格为 `0 CU`。
    6. 一旦遇到非瞬态错误（鉴权失败 `401/403`、账号冻结、CU 余额耗尽）或触发 Kill Switch / 预算上限，立即终止蹲卡绝不死循环。
    7. 若为 `always_on` 端点在 VM 被回收后触发断线自愈，自愈同样复用该端点的 `accelerator_fallback` 回退链。
- **备选方案与取舍**：
  - *一期直接做跨账号/跨平台抢卡池*：会显著增加 SQLite 多账号原子容量/月预算预扣的锁复杂度，且单账号多档回退已能解决 90% 的 Colab 缺卡痛点，因此首版聚焦单账号，保持模型简洁。

### 2. 纯环回无头 ComfyUI Worker 与一卡多模型懒下载热切

- **为什么选无头 ComfyUI 而非 SwarmUI / Forge / Fooocus / `sd.cpp` / 原生 Diffusers**：
  - `Anima`（`Qwen3-0.6B` + `Qwen-Image VAE` + `Cosmos-Predict2` DiT）、`WAI-ANIMA`、`WAI-Illustrious v17` 与 `Qwen-Image-2.1` 全部由 ComfyUI 第一时间原生支持，且 ComfyUI 自带成熟的显存动态 offload（`--lowvram`/`--normalvram`）和切模型自动释放旧权重机制。
  - SwarmUI 依赖重型 .NET 运行时且自带割裂的历史/账号体系；Forge/Fooocus 对 2026 新 DiT 模型滞后；直接用无头 ComfyUI + GPU.Boats 自建薄封装 Worker 既保留最强模型生态，又复用既有 `127.0.0.1` 安全边界。
- **远端 GPU VM 内部架构**：
  - 启动时拉取锁定版本（pinned commit/tag）的纯净 ComfyUI（不装 ComfyUI-Manager 或任意第三方自定义节点），仅在 `127.0.0.1:8188` 启动，并按 `active_accelerator` 自动匹配显存参数：
    - `T4`（15 GiB，SM 7.5）：`--lowvram --fp16-vae --disable-smart-memory`（避免 Turing 架构触发原生 FP8 算子陷阱，采用兼容 fp16/weight-cast 路径）。
    - `L4`（24 GiB，SM 8.9）：`--normalvram`。
    - `A100`（40/80 GiB，SM 8.0）：`--highvram`。
  - GPU.Boats 的薄封装环回 HTTP Worker（监听 `127.0.0.1:<worker_port>`，校验 `Authorization: Bearer <WORKER_TOKEN>`）提供两个内部端点：
    - `GET /healthz`：回报 ComfyUI 存活状态、`active_accelerator`、`/content` 剩余磁盘 GB、已下载模型与当前阶段。
    - `POST /v1/image/generate`：接收结构化校验后的请求（`preset_id`、`mode: "txt2img" | "img2img" | "edit"`、`prompt`、`negative_prompt`、`width`、`height`、`steps`、`cfg`、`seed`、`batch_size`、`denoise`、可选远端参考图路径 `input_image_path`）。
    - 执行流程：
      1. 检查该预设所需的 `.safetensors` 文件是否已存在于 `/content/ComfyUI/models/...`；缺失时才通过 `huggingface_hub`（开启 `hf_transfer`）按需懒下载。下载前检查剩余磁盘空间，若不足 `15 GiB` 则按 LRU 淘汰未活跃的主模型 checkpoint（保留活跃共享编码器与 VAE）。
      2. 按预设与模式渲染服务端固化的 ComfyUI API Workflow JSON，提交至 `http://127.0.0.1:8188/prompt` 并轮询 `/history/{prompt_id}`，将结果 PNG 保存到 `/content/gpuboats_out/<gen_id>_<i>.png`。
      3. 仅返回轻量化元数据 JSON（`output_paths`、`resolved_seeds`、`timings_ms`、`model_download_ms`），确保远低于 16 MiB JSON 上限。
- **控制面二进制传输与持久化**：
  - `img2img` / `edit` 场景：控制面先校验上传图片的魔数（PNG/JPEG/WebP）、大小（`<= 16 MiB`）与分辨率（`<= 4096px`），写临时文件后经 `provider.upload_file` 传至 `/content/gpuboats_in/<req_id>.png` 并在完成后清理。
  - 出图后：控制面通过 `provider.download_file` 拉回每张原图，计算 SHA-256 后存入 `ArtifactObjectStore`（键路径 `image-studio/{endpoint_id}/{generation_id}/{index}.png`），并在 SQLite `image_generations` 写入完整可复现元数据。

### 3. 首版 4 款预置生图模型目录（`src/gpu_boats/image_presets.py`）

由 `estimator.py`、`endpoints.py` 与远端 Worker 共享同一份只读注册表：

| `preset_id` | 展示名称 | 架构 / 工作流族 | 支持模式 | Hugging Face 权重来源 | 默认步数 / CFG / 采样器 | 最低推荐显卡 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `wai-anima` | WAI-ANIMA v1.0 | Anima DiT（`UNETLoader` + `qwen_3_06b_base` + `qwen_image_vae`） | `txt2img`、`img2img` | `diffusionmodels1254ani/waiANIMA`（`waiANIMA_v10.safetensors`）+ `circlestone-labs/Anima` 编码器/VAE | 28 / 4.5 / `er_sde` | T4（lowvram）/ L4+（流畅） |
| `anima-turbo` | Anima Turbo v1.2b | Anima 蒸馏极速 DiT | `txt2img`、`img2img` | `circlestone-labs/Anima`（`anima-turbo-v1.2b.safetensors` + 编码器/VAE） | 10 / 1.0 / `euler` | T4+ |
| `wai-illustrious` | WAI-Illustrious SDXL v17 | SDXL 单文件 Checkpoint | `txt2img`、`img2img` | `LyliaEngine/waiIllustriousSDXL_v170`（`waiIllustriousSDXL_v170.safetensors`） | 25 / 6.0 / `euler_ancestral` | T4+ |
| `qwen-image-2.1` | Qwen-Image 2.1 | Qwen-Image 统一生图/修图 DiT | `txt2img`、`img2img`、`edit` | `Qwen/Qwen-Image-2.1`（ComfyUI 拆分/safetensors 权重） | 20 / 4.0 / `euler` | L4+（T4 标记为 `risky` 低显存） |

- **`MockProvider` 零 CU 联调支持**：在 `provider_mode="mock"` 下，`MockProvider` 无需真实 GPU，直接返回确定性有效 PNG 字节并完整走通 `ArtifactObjectStore`、SQLite 画廊与前端渲染，保证 CI 与本地全链路验证 `0 CU`。

### 4. API 与原生极简画室界面

- **OpenAI 兼容生图接口（同时兼容 Open WebUI / Cherry Studio / OpenAI SDK）**：
  - `POST /api/v1/endpoints/{id}/images/generations`：支持 `model`（映射 `preset_id`）、`prompt`、`n`（1..4）、`size`（如 `896x1152` / `1024x1024` / `1152x896`）、`response_format`（`"url"` 或 `"b64_json"`）及扩展字段 `negative_prompt`、`seed`、`steps`、`cfg`，返回标准 OpenAI `{"created": ..., "data": [...]}` 并附带 `generation_id` 与 `seeds`。
  - `POST /api/v1/endpoints/{id}/images/edits`：Multipart 表单上传 `image`、`prompt`、`model`、`n`、`size`、`denoise`（0.1..1.0）、`mode`（`"img2img"` 或 `"edit"`）、`negative_prompt`、`seed`。
- **画室与画廊接口**：
  - `GET /api/v1/image-presets`：返回 4 款预置模型元数据、支持模式、默认尺寸与各显卡适配说明。
  - `GET /api/v1/image-studio/generations`：分页查询永久画廊（支持按 `endpoint_id`、`preset_id`、`mode` 过滤，遵循 RBAC 权限）。
  - `GET /api/v1/image-studio/generations/{gen_id}/images/{index}`：从 `ArtifactObjectStore` 流式返回持久化 PNG（带 `Cache-Control: private, max-age=86400` 与 `X-Content-Type-Options: nosniff`）。
  - `DELETE /api/v1/image-studio/generations/{gen_id}`：同步删除 SQLite 元数据与对象存储中的图片对象。
- **前端原生画室（`web/src/components/ImageStudioView.tsx`）**：
  - 顶部 **GPU 抢卡与保活状态条**：选择/新建图片端点，实时显示 `sleeping` / `hunting`（轮次与目标卡型）/ `warming` / `warm`（实际卡型徽章如 `L4` 与当日 CU 进度），一键 **抢卡启动 / 取消蹲卡 / 关机停费**。
  - 中部 **永久画廊区**：响应式瀑布流/网格展示历史成图，支持灯箱大图查看、复制参数、一键 **复刻参数**、一键 **设为底图继续画**（自动切入图生图/修图模式）、下载原图与删除。
  - 底部 **极简提示词输入区**：4 款模型预设快捷切换、提示词输入框、可选拖拽上传参考图（上传后自动露出 `denoise` 重绘滑块；选 `Qwen-Image 2.1` 时提供 `指令修图` 开关）、画幅比例（竖图 `896x1152` / 方图 `1024x1024` / 横图 `1152x896`）、出图张数（1~4），以及默认折叠的高级参数区（`Negative Prompt`、`Seed`、`Steps`、`CFG`）。

## Risks / Trade-offs（风险与缓解）

- **[后台蹲卡触发 Colab 风控/限流]** → 强制硬性校验下限：`inter_tier_cooldown_seconds >= 3`（默认 5 秒）、`round_backoff_seconds` 每项 `>= 60` 秒、硬性 `max_duration_seconds` 上限（最高 4 小时），遇到 `401/403` 或零余额立即中止绝不重试。
- **[首次安装 ComfyUI 与懒下载模型耗时约 2~5 分钟]** → 通过 `/healthz` 与端点状态明细实时上报阶段（`installing_comfyui` / `downloading_model` / `loading_model` / `sampling`），避免前端假死感；仅按需拉取当前请求的模型，不一次性全量下载。
- **[连续切换 4 个模型可能撑爆 Colab `/content` 磁盘]** → 每次懒下载前检查剩余磁盘，不足 `15 GiB` 时自动按 LRU 清理未活跃主模型 checkpoint，空间仍不足时返回明确 `INSUFFICIENT_REMOTE_DISK` 错误。
- **[T4 15 GiB 显存跑重型 DiT 模型（如 `Qwen-Image-2.1`）存在 OOM 风险]** → 预检明确将 `Qwen-Image-2.1` 在 `T4` 上标为 `risky` 低显存告警；当 `active_accelerator == "T4"` 时强制以 `--lowvram` 启动并限制单边分辨率 `<= 1280px`。
- **[既有部署的 SQLite 升级兼容性]** → `Storage.init()` 执行幂等 `ALTER TABLE model_endpoints ADD COLUMN ...`（提供安全默认值）及 `CREATE TABLE IF NOT EXISTS image_generations (...)`，不破坏现有端点与 CU 账本数据。
- **[大图片读写阻塞单写事件循环]** → 严格校验上传体积（`<= 16 MiB`）与图片魔数，将 SHA-256 哈希和同步对象存储 I/O 放至 `asyncio.to_thread` 执行。

## Migration Plan（迁移与回滚方案）

1. **数据库迁移**：在 `Storage.init()` 中幂等新增 `model_endpoints` 扩展列（`accelerator_fallback_json`、`hunting_config_json`、`active_accelerator`、`active_high_mem`、`hunting_started_at`、`hunting_attempts`、`next_hunt_at`、`hunting_status_detail`）并创建 `image_generations` 表；既有端点自动保持单卡非蹲卡默认行为，零破坏性变更。
2. **后端发布**：按顺序落地 `image_presets.py`、`colab.py`（`high_mem`/`fast_fail`）、`endpoints.py` 抢卡与 ComfyUI Worker、`estimator.py` 图片预检、`api.py` OpenAI 图片与画廊路由以及 `mock.py` 确定性出图。
3. **前端发布**：构建 `ImageStudioView.tsx` 与 `EndpointsView.tsx` 抢卡配置界面并打包至 `web/dist/`。
4. **回滚策略**：新增列均具安全默认值且不触碰现有 `llm`/`embedding`/`rerank` 主链路；如需回滚，只需休眠正在运行的图片端点释放远端 GPU，切回上一版本服务包即可。

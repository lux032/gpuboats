# 07 · 开源媒体画室（MiniMax H3 / 自定义模型 & LoRA）与手动抢卡指南

GPU.Boats 的 **极简画室（Media / Image Studio）** 已升级为可扩展的多模型与 LoRA 媒体工坊底座，并与 **单账号可视化抢卡 / 后台蹲卡（GPU Preemption Hunting）** 深度结合：

- **免复杂节点图（零野节点安全红线）**：远端 GPU 仅在 `127.0.0.1` 环回运行纯净锁定版 ComfyUI `v0.49.0`（`--disable-all-custom-nodes`，零公网端口、零 Cloudflare Tunnel）。
- **可扩展模型 + LoRA + 热卡动态下发**：内置 5 款主力模型（含首发接入的 **MiniMax H3-Image**），同时支持在控制台注册自定义 Hugging Face 模型与 LoRA，**新增或热切模型/LoRA 无需重启热卡**。
- **卡型自适应量化**：例如 `MiniMax H3-Image` 抢到 Blackwell **`G4`（96 GB VRAM，仅 ~10.5 CU/hr）** 时自动选用原生 `NVFP4`（~27.4 GiB）；抢到 `A100`/`H100`/`L4` 时自动选用 `pruned_int8_convrot`（~45.9 GiB），避免非 Blackwell 模拟降速。
- **可视化手动编排抢卡顺序**：画室顶部与端点编辑弹窗均可自由增删 GPU 档位、上下移动排序、逐档独立开关 `High-RAM`，并提供一键策略模板。
- **异步任务队列与实时进度**：支持下载大权重与采样步数进度实时追踪、刷新页面不丢失任务、排队取消与运行中中断。

---

## 1. 内置 5 款主力生图模型（支持扩展自定义模型与 LoRA）

| 预设 ID | 模型名称 | 定位与特点 | 支持模式 | 推荐显卡 |
| :--- | :--- | :--- | :--- | :--- |
| `wai-anima` | **WAI-ANIMA v1.0** | 二次元插画主力（Anima DiT），支持 Danbooru 标签与自然语言混写 | `txt2img`、`img2img` | T4（lowvram）/ L4+ |
| `anima-turbo` | **Anima Turbo v1.2b** | 蒸馏极速版（8~12 步出图），适合高频抽卡试提示词 | `txt2img`、`img2img` | T4+ |
| `wai-illustrious` | **WAI-Illustrious SDXL v17** | 经典 SDXL 二次元标杆，海量动漫角色与画风标签原生识别度极高 | `txt2img`、`img2img` | T4+ |
| `qwen-image-2.1` | **Qwen-Image 2.1** | 通义千问统一生图与指令修图底座，强中文理解 | `txt2img`、`img2img`、`edit`（单图） | L4 / A100 |
| `minimax-h3-image` | **MiniMax H3-Image** | 33B 单流 DiT，6 步蒸馏出图，原生支持多图参考编辑（`<Picture 1>`..`<Picture 4>`），与二期 H3-Video 共享 `Qwen3-VL-32B` 编码器 | `txt2img`、`edit`（1~4 张参考图） | **G4 (96G, NVFP4)** / H100 / A100(HM) / L4(HM)；**不支持 T4** |

---

## 2. Web 控制台上手流程

1. **手动配置抢卡顺序**：
   - 在 **极简画室** 顶部点击 **「抢卡策略 / 端点设置」**（或创建新画室端点）。
   - 玩 **MiniMax H3-Image**（以及后续二期 H3-Video）推荐一键套用 **「H3 / 大模型大卡」** 模板：`G4(HM) → H100(HM) → A100(HM) → L4(HM)`（自动剔除跑不动 33B 模型的 `T4`）。
   - 日常画动漫图可切回 **「日常省钱画图」**：`L4 → T4`。
   - 你也可以随时通过上移/下移箭头调整顺序、增删档位或单独勾选每档的 `High-RAM`（仅休眠态可改）。
2. **选模型、挂 LoRA、上传多参考图**：
   - 选中模型胶囊（系统会自动标出当前显卡与模型的兼容度；若在 `T4` 热卡上尝试 `MiniMax H3-Image` 会提前拦截预警）。
   - 点击 **「模型 / LoRA 管理」** 可直接填 Hugging Face 仓库与 `.safetensors` 路径注册自定义模型（绑定 `sdxl`、`anima`、`qwen_image` 或 `minimax_h3_image` 家族）或 LoRA，立即可在当前热卡使用。
   - 选 `MiniMax H3-Image` 时可一次上传 **1~4 张参考图**，在提示词中用 `<Picture 1>`、`<Picture 2>` 等引用进行融合与修图。
3. **异步生成与画廊归档**：
   - 提交后顶部异步队列条实时展示 `queued → downloading → running (step X/Y) → uploading → succeeded`，刷新页面不丢进度，随时可点 **取消**。
   - 完成后自动归档至永久画廊（保留所用 LoRA 与全部参考图摘要），关机停费（`0 CU`）后依然可浏览、下载与一键复刻。

---

## 3. REST API 与 CLI 速查

### 3.1 通过 CLI 创建 H3 大卡抢卡画室端点

```bash
gpu-boats endpoints create \
  --id h3-studio \
  --account acc-colab \
  --capability image \
  --engine comfyui \
  --model minimax-h3-image \
  --accelerator G4 \
  --fallback "G4:high-mem,H100:high-mem,A100:high-mem,L4:high-mem" \
  --hunt \
  --hunt-max-seconds 3600 \
  --max-daily-cu 40
```

### 3.2 查询模型目录（带卡型自适应元数据）与注册自定义模型 / LoRA

```bash
# 查询合并后的内置 + 自定义模型目录（按 G4 计算体积与兼容性）
curl -sS "http://127.0.0.1:8000/api/v1/media-studio/models?accelerator=G4" \
  -H "Authorization: Bearer $GPU_BOATS_API_KEY"

# 注册自定义 Hugging Face 模型（需 endpoints:manage 权限）
curl -sS -X POST "http://127.0.0.1:8000/api/v1/media-studio/models" \
  -H "Authorization: Bearer $GPU_BOATS_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "id": "my-sdxl-mix",
    "display_name": "My SDXL Mix",
    "family": "sdxl",
    "primary_repo_id": "artist/my-sdxl-mix",
    "primary_repo_file": "my_sdxl_mix_v1.safetensors",
    "size_gib": 6.6
  }'

# 注册自定义 LoRA（需 endpoints:manage 权限）
curl -sS -X POST "http://127.0.0.1:8000/api/v1/media-studio/loras" \
  -H "Authorization: Bearer $GPU_BOATS_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "id": "anime-ink-lora",
    "display_name": "Anime Ink Style",
    "family": "anima",
    "repo_id": "artist/anima-loras",
    "repo_file": "anime_ink.safetensors",
    "default_strength": 0.75
  }'
```

### 3.3 提交异步生成任务与查询进度 / 取消

```bash
# 提交 MiniMax H3-Image 多图参考编辑异步任务（返回 HTTP 202 + task_id）
curl -sS -X POST "http://127.0.0.1:8000/api/v1/endpoints/h3-studio/studio/tasks" \
  -H "Authorization: Bearer $GPU_BOATS_API_KEY" \
  -F "images=@./char.png" \
  -F "images=@./scene.png" \
  -F "model=minimax-h3-image" \
  -F "mode=edit" \
  -F "prompt=Place the character from <Picture 1> into the rainy neon alley of <Picture 2>" \
  -F "size=1536x1536"

# 查询任务实时进度（含 downloading/sampling 步数与完成后关联的 generation_id）
curl -sS "http://127.0.0.1:8000/api/v1/media-studio/tasks/$TASK_ID" \
  -H "Authorization: Bearer $GPU_BOATS_API_KEY"

# 取消排队或采样中的任务
curl -sS -X POST "http://127.0.0.1:8000/api/v1/media-studio/tasks/$TASK_ID/cancel" \
  -H "Authorization: Bearer $GPU_BOATS_API_KEY"
```

### 3.4 同步 OpenAI 兼容图片接口（`/images/generations` 与 `/images/edits`）

既有 OpenAI 兼容接口保持完全向后兼容，并扩展支持 `loras` 与多张 `images` 上传：

```bash
curl -sS -X POST "http://127.0.0.1:8000/api/v1/endpoints/h3-studio/images/generations" \
  -H "Authorization: Bearer $GPU_BOATS_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "minimax-h3-image",
    "prompt": "a handmade plush fox floating above a sunlit summer meadow, studio photography",
    "n": 1,
    "size": "1536x1536",
    "response_format": "url"
  }'
```

---

## 4. 安全、防风控与磁盘治理说明

- **防风控蹲卡护栏**：切档冷却下限 `3s`（默认 `5s`），轮次退避下限 `60s`（默认 `60s → 120s → 180s`），最长蹲卡上限 `4 小时`；遇鉴权/配额错误立即中止。
- **两级 LRU 磁盘自愈与共享大编码器保护**：下载大权重前动态预留 `max(15 GiB, 单文件体积 + 2 GiB)` 空间；优先淘汰非活跃模型主权重与闲置 LoRA，最大限度保留共享的 `Qwen3-VL-32B` 等大编码器（二期同卡热切 H3-Video 时可直接复用，免重下 25 GiB）。
- **显存档位自适应**：`T4` 使用 `--lowvram`；`L4`（24G）与 `A100`（40G）使用 ComfyUI `v0.49.0` 原生 Dynamic VRAM 避免大模型 OOM；`G4`（96G）与 `H100`（80G）启用 `--highvram` 榨干吞吐。

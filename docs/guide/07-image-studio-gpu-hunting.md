# 07 · 极简开源生图画室与单账号抢卡蹲守指南

GPU.Boats 新增 **极简画室（Image Studio）** 与 **单账号多档显卡抢占 / 后台蹲卡（GPU Preemption Hunting）** 能力：

- **免复杂节点图**：远端 GPU 仅在 `127.0.0.1` 环回运行无头 ComfyUI Worker（零公网端口、零 Cloudflare Tunnel），前端提供类 GPT / Midjourney 的极简打字生图与参考图上传体验。
- **一卡多模型按需热切**：抢到一张卡后，无需停机重抢即可按需懒下载并热切换 4 款主力开源模型。
- **多档回退抢卡 + 后台防风控蹲卡**：支持按优先级链（如 `L4 → A100 --high-mem → T4`）依次试探抢卡，全缺卡时以低频安全退避间隔在后台持续蹲卡（蹲卡期间 **0 CU**），支持随时取消。
- **关机不丢图的永久画廊**：每张成图及其完整参数（Prompt、Negative Prompt、模型、Seed、尺寸、Denoise）自动落盘到 `ArtifactObjectStore`（本地或 S3 / Cloudflare R2），休眠停费后依然永久可浏览、下载与一键复刻。

---

## 1. 首版预置 4 款主力生图模型

| 预设 ID | 模型名称 | 定位与特点 | 支持模式 | 推荐显卡 |
| :--- | :--- | :--- | :--- | :--- |
| `wai-anima` | **WAI-ANIMA v1.0** | 二次元插画主力（Anima DiT），支持 Danbooru 标签与自然语言混写 | `txt2img`、`img2img` | T4（lowvram）/ L4+ |
| `anima-turbo` | **Anima Turbo v1.2b** | 蒸馏极速版（8~12 步出图），适合高频抽卡试提示词 | `txt2img`、`img2img` | T4+ |
| `wai-illustrious` | **WAI-Illustrious SDXL v17** | 经典 SDXL 二次元标杆，海量动漫角色与画风标签原生识别度极高 | `txt2img`、`img2img` | T4+ |
| `qwen-image-2.1` | **Qwen-Image 2.1** | 通义千问统一生图与指令修图底座，强中文理解，支持自然语言换装修图 | `txt2img`、`img2img`、`edit` | L4 / A100（T4 为 lowvram 试部署） |

---

## 2. 3 步开始使用（Web 控制台）

1. **进入「极简画室」**：在左侧导航栏点击 **极简画室（Image Studio）**。
2. **一键创建抢卡画室端点**：首次进入点击顶部 **「一键创建抢卡画室端点」**，系统会自动为你的 Colab / 常驻算力账号创建一个 `capability="image"` 端点，并预配好 `L4 → A100 (High-Mem) → T4` 回退链与后台蹲卡。
3. **抢卡启动并抽卡**：
   - 点击 **「抢卡启动」**：若 L4 缺卡会自动按 5s 防风控冷却依次尝试 `A100 --high-mem` 与 `T4`；若整轮均缺卡则进入 **抢卡蹲守中（`hunting`，0 CU）** 自动低频重试，随时可点 **「取消蹲卡」**。
   - 选一个模型胶囊，输入提示词按 `Ctrl + Enter`（或点 **立即抽卡**）。
   - 想做**图生图**或**指令换装修图**：点 **「上传参考图」**（或在画廊任意图上点 **「做底图」**）；切换到 `Qwen-Image 2.1` 时即可选择 **指令换装修图（Edit）**，直接输入修改指令。
   - 画完记得点击顶部 **「关机停费 (0 CU)」**（或等待 `scale_to_zero` 闲置自动休眠），已生成图片永久保留在画廊中。

---

## 3. CLI 与 OpenAI 兼容 API 调用

### 3.1 通过 CLI 创建带回退链与蹲卡的画室端点

```bash
gpu-boats endpoints create \
  --id anime-studio \
  --account acc-colab \
  --capability image \
  --engine comfyui \
  --model wai-anima \
  --accelerator L4 \
  --fallback "L4,A100:high-mem,T4" \
  --hunt \
  --hunt-max-seconds 3600 \
  --max-daily-cu 25
```

### 3.2 调用 OpenAI 兼容文生图接口（`/images/generations`）

```bash
curl -sS -X POST "http://127.0.0.1:8000/api/v1/endpoints/anime-studio/images/generations" \
  -H "Authorization: Bearer $GPU_BOATS_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "wai-anima",
    "prompt": "masterpiece, 1girl, solo, kita ikuyo, golden hour sunset street, vibrant anime illustration",
    "n": 2,
    "size": "896x1152",
    "response_format": "url"
  }'
```

### 3.3 调用图生图 / Qwen-Image 指令修图接口（`/images/edits`）

```bash
curl -sS -X POST "http://127.0.0.1:8000/api/v1/endpoints/anime-studio/images/edits" \
  -H "Authorization: Bearer $GPU_BOATS_API_KEY" \
  -F "image=@./reference.png" \
  -F "model=qwen-image-2.1" \
  -F "mode=edit" \
  -F "prompt=把校服换成黑色机能风夹克，背景改为霓虹雨夜街头" \
  -F "size=1024x1024"
```

---

## 4. 安全与防风控说明

- **防风控蹲卡护栏**：切档冷却下限 `3s`（默认 `5s`），轮次退避下限 `60s`（默认 `60s → 120s → 180s`），最长蹲卡上限 `4 小时`；遇鉴权/配额错误立即中止。
- **按实际抢到卡型计费**：即便首选 `L4`，回退抢到 `T4` 后仍严格按 `T4` 费率（`1.96 CU/hr`）记账并自动切换 `--lowvram` 显存档位。
- **远端磁盘自愈**：切换多模型时若 `/content` 剩余空间低于 `15 GiB`，Worker 会自动按 LRU 淘汰未活跃模型主权重（保留活跃共享编码器与 VAE）。

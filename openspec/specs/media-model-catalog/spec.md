# media-model-catalog Specification

## Purpose

为 GPU.Boats 媒体工坊提供声明式内置模型目录、基于实际卡型的权重变体自适应解析、持久化自定义 Hugging Face 模型与 LoRA 注册管理，以及向远端热卡动态下发资产清单的能力，消除模型扩展对代码改动与重启 GPU 的依赖。

## Requirements

### Requirement: 声明式媒体模型目录与卡型自适应权重变体解析
系统 SHALL 维护声明式内置媒体模型目录（含既有 4 款预设、`minimax-h3-image` 与 `moss-image-sft`），并根据目标或当前实际获取的 `active_accelerator` 自动解析匹配的量化权重变体与兼容性提示。

#### Scenario: 按实际显卡架构自动选择 MiniMax H3-Image 权重变体
- **WHEN** 系统为 `minimax-h3-image` 解析运行资产，且端点 `active_accelerator` 为 Blackwell 架构 `G4` 或非 Blackwell 架构 `A100`/`L4`/`H100`
- **THEN** `G4` 自动解析支持原生 4-bit 加速的变体（或等效高吞吐变体），`A100`/`L4`/`H100` 自动解析 `pruned_int8_convrot` 权重与非 NVFP4 文本编码器，并在目录元数据中标注 `T4` 为不兼容或高风险档位

#### Scenario: 查询统一模型目录并保持旧版预置接口兼容
- **WHEN** 已鉴权客户端调用 `GET /api/v1/media-studio/models`（或既有 `GET /api/v1/image-presets`）
- **THEN** 接口返回合并后的内置与用户自定义模型目录，包含 `id`、`display_name`、`source`（`builtin` 或 `custom`）、`media_kind`、`family`、`supported_modes`、`min_gpu_tier`、默认采样参数及可选按当前卡型计算的兼容性状态，其中包含内置 `moss-image-sft` 预设

#### Scenario: 返回 MOSS-Image SFT 预设的 2K 推荐画幅与共享编码器资产清单
- **WHEN** 已鉴权客户端查询 `moss-image-sft` 预设元数据
- **THEN** 目录返回 `family="moss_image"`、`supported_modes=["txt2img","img2img"]`、`min_gpu_tier="L4"`、`t4_risky=true`、默认 `1024x1536` 与覆盖原生 2K 的推荐画幅，以及 `Comfy-Org/MOSS-Image` 的 `moss_image_sft_int8_convrot.safetensors`、共享 `qwen3.5_9b_w4a8_gptq.safetensors` 与共享 `flux2-vae_small.safetensors` 资产清单

### Requirement: 用户自定义 Hugging Face 模型注册与管理
系统 SHALL 允许具备端点管理权限的用户通过 API 注册、查询与删除绑定到受控架构家族（`sdxl`、`anima`、`qwen_image`、`minimax_h3_image`、`moss_image`）的自定义 Hugging Face 模型，并严格校验仓库路径与文件名安全性；既有数据库在启动时 SHALL 幂等升级表约束以支持全部受控家族（含自定义 LoRA 家族约束）。

#### Scenario: 注册合法的自定义 SDXL 或 Anima 微调模型
- **WHEN** 管理员向 `POST /api/v1/media-studio/models` 提交唯一 `id`、`display_name`、`family="sdxl"`、合法 Hugging Face `repo_id` 与 `.safetensors` 权重路径
- **THEN** 系统将模型配置持久化至 SQLite `media_custom_models` 表并返回 HTTP `201`，随后模型目录查询与生成接口立即可引用该自定义模型

#### Scenario: 在升级后的既有数据库中注册自定义 MOSS-Image 模型与 LoRA
- **WHEN** 既有 SQLite 数据库完成启动迁移后，管理员注册 `family="moss_image"` 的自定义模型（如 `MOSS-Image Base` 或社区衍生 `.safetensors`）与 `family="moss_image"` 的 LoRA
- **THEN** 系统不因旧表 `CHECK` 约束失败而报错，自定义模型自动继承共享 `Qwen3.5-9B` 文本编码器与 `flux2-vae_small` VAE 资产，且历史自定义记录完整保留

#### Scenario: 拒绝非法 Hugging Face 路径、不支持家族或重复 ID 的注册
- **WHEN** 调用方提交包含路径穿越（`..`）、非 `.safetensors` 扩展名、未知 `family` 或与内置/既有模型冲突的 `id`
- **THEN** API 返回 HTTP `422` 或 `409` 拒绝注册，且不写入任何数据库记录

#### Scenario: 删除自定义模型并拒绝删除内置预设
- **WHEN** 管理员调用 `DELETE /api/v1/media-studio/models/{model_id}`
- **THEN** 若目标为用户自定义模型则成功删除并返回 HTTP `204`；若目标为内置预设则返回 HTTP `400` 拒绝删除

### Requirement: 用户自定义 Hugging Face LoRA 注册与家族兼容性校验
系统 SHALL 允许用户注册、列出与删除挂载到受控架构家族的 Hugging Face LoRA 资产，并在生成请求引用 LoRA 时校验家族匹配度、数量上限与权重强度范围。

#### Scenario: 注册合法 LoRA 并在兼容模型生成时挂载
- **WHEN** 管理员通过 `POST /api/v1/media-studio/loras` 注册 `family="anima"` 的 `.safetensors` LoRA，随后在 `wai-anima` 生成请求中附带该 LoRA 及合法强度（如 `strength=0.8`）
- **THEN** 系统接受该请求并将 LoRA 资产清单与强度下发至远端 Worker，在对应工作流中插入 LoRA 加载节点执行推理

#### Scenario: 拦截跨家族 LoRA、超限数量或越界强度
- **WHEN** 生成请求将 `family="sdxl"` 的 LoRA 挂载至 `family="minimax_h3-image"` 模型，或单次挂载超过 `4` 个 LoRA，或强度超出 `[-2.0, 2.0]`
- **THEN** API 在触达远端 GPU 之前返回 HTTP `422`（`INVALID_LORA_CONFIG`）拒绝请求

### Requirement: 向远端热卡动态下发模型与 LoRA 资产清单
控制面 SHALL 在每次生成任务中向远端 ComfyUI Worker 动态传递已校验的解析后模型与 LoRA 资产清单，使新注册或切换的自定义模型与 LoRA 在不重启或释放当前热卡的前提下立即可用。

#### Scenario: 在不重启热卡的情况下使用新注册的自定义模型与 LoRA
- **WHEN** 媒体端点处于 `warm` 状态，管理员新注册一个自定义模型与一个兼容 LoRA 并立即向该端点提交生成任务
- **THEN** 控制面将完整资产清单随任务载荷下发给远端 Worker，Worker 按需从 Hugging Face 懒下载对应文件、校验磁盘与路径安全后在同一热卡上完成生成，全过程不触发端点重启

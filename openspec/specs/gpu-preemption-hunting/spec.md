# gpu-preemption-hunting Specification

## Purpose

为 GPU.Boats 模型端点提供单账号多档显卡回退抢占与有界后台蹲卡（hunting）能力，支持 Colab `--high-mem` 与快速切档、防风控退避重试、零 CU 随时取消，并按实际抢到的卡型进行精准 CU 计费与显存适配。

## Requirements

### Requirement: Colab 高内存档位申请与快速切档试探
Colab Provider SHALL 支持可选的 `high_mem` 参数（为 GPU 档位传递 `--high-mem`）以及 `fast_fail` 参数（注入 `COLAB_CLI_ASSIGN_RETRIES=0`），确保多档回退抢卡时单档缺卡能快速返回而不被 CLI 内部重试阻塞。

#### Scenario: 申请带高内存参数的 Colab A100
- **WHEN** 调用 `ColabProvider.create_runtime()` 且传入 `accelerator="A100"`、`high_mem=True` 与 `fast_fail=True`
- **THEN** Provider 执行 `colab --auth oauth2 new --session <name> --gpu A100 --high-mem`，并在子进程环境中注入 `COLAB_CLI_ASSIGN_RETRIES=0`

#### Scenario: 拒绝在非 GPU 档位启用高内存参数
- **WHEN** 调用方在 `accelerator="CPU"` 的候选档位上配置 `high_mem=True`
- **THEN** 请求校验返回 HTTP `422` 拒绝该配置

### Requirement: 单账号有序显卡回退链
端点 SHALL 支持在其绑定账号上配置有序的 `accelerator_fallback` 候选列表（每项包含 `accelerator` 与 `high_mem`），唤醒时按顺序逐档试探预算允许的卡型，并在失败档位之间强制等待冷却间隔。

#### Scenario: 从缺卡的 L4 依次回退到 A100 high-mem 再到 T4 并成功抢卡
- **WHEN** 端点配置 `accelerator_fallback=[{L4, false}, {A100, true}, {T4, false}]`，唤醒时 Colab 返回 L4 与 A100 缺卡而 T4 申请成功
- **THEN** `EndpointManager` 在各失败档位间至少等待 `inter_tier_cooldown_seconds`，成功获取 T4 运行时，持久化 `active_accelerator="T4"` 与 `active_high_mem=false`，并将端点从 `warming` 推进至 `warm`

#### Scenario: 跳过超出当日剩余预算的高价档位
- **WHEN** 端点当日剩余 CU 预算足以支撑 `T4` 启动但低于 `A100` 最低启动 CU 门槛
- **THEN** 回退循环直接跳过 `A100`（不对其调用 `colab new`），转而尝试 `T4`

#### Scenario: 未配置回退链的既有端点保持单档唤醒行为
- **WHEN** 端点的 `accelerator_fallback` 为空列表
- **THEN** 唤醒行为与仅尝试一次 `[{accelerator: ep.accelerator, high_mem: false}]` 完全一致

### Requirement: 带防风控退避的后台 `hunting`（蹲卡）状态
当 `hunting_config.enabled` 为 `true` 且整轮回退链因瞬态缺卡全部失败时，端点 SHALL 转入 `state="hunting"`，启动有界后台退避重试循环，直至成功抢到显卡、被取消或达到最大蹲卡时长。

#### Scenario: 首轮缺卡后进入 `hunting` 并在后续轮次抢卡成功
- **WHEN** 第 1 轮所有候选卡型均返回瞬态缺卡错误且 `hunting_config.enabled=true`
- **THEN** 端点转入 `state="hunting"`，记录 `hunting_started_at`、`hunting_attempts`、`next_hunt_at` 与 `hunting_status_detail`，按配置退避等待（`>= 60s`）后继续重试，抢到卡后转入 `warming -> warm` 并发送 `endpoint.state_changed` 通知

#### Scenario: 强制执行防风控参数下限与上限校验
- **WHEN** 调用方提交 `inter_tier_cooldown_seconds < 3`、任一 `round_backoff_seconds < 60` 或 `max_duration_seconds > 14400`
- **THEN** API 返回 HTTP `422` 拒绝该蹲卡配置

#### Scenario: 遇到鉴权或配额耗尽等非瞬态错误时立即中止蹲卡
- **WHEN** 蹲卡过程中 Provider 返回鉴权失败（`401`/`403`）、账号冻结或 CU 配额耗尽错误
- **THEN** 蹲卡循环立即终止不再重试，将端点置为 `error`（或因预算暂停置为 `sleeping`），并在 `last_error` 中记录脱敏后的错误原因

#### Scenario: 达到最大蹲卡时长后干净退出
- **WHEN** 后台蹲卡累计耗时达到 `hunting_config.max_duration_seconds` 仍未抢到显卡
- **THEN** 端点退出 `hunting`，转入 `sleeping` 并设置 `pause_reason="hunt_timeout"`，蹲卡期间记账为 `0 CU`，并发送 `endpoint.state_changed` 事件

### Requirement: 蹲卡期间支持零 CU 随时取消与并发推理拦截
运维或用户 SHALL 能在端点处于 `hunting` 状态时随时通过 `POST /api/v1/endpoints/{id}/sleep` 取消蹲卡，确保 `0 CU` 计费且绝不泄漏远端运行时。

#### Scenario: 在尚未抢到卡时手动取消蹲卡
- **WHEN** 操作者对 `state="hunting"` 的端点调用 `POST /api/v1/endpoints/{id}/sleep`
- **THEN** 系统取消后台蹲卡任务，确认未创建任何远端运行时，将端点置为 `state="sleeping"` 与 `pause_reason="manual"`，清空蹲卡进度字段，且累计计费 `0 CU`

#### Scenario: 蹲卡期间拒绝推理请求并返回重试提示
- **WHEN** 有推理请求发往当前处于 `state="hunting"` 的端点
- **THEN** API 返回 HTTP `503`（错误码 `ENDPOINT_HUNTING`）及 `Retry-After` 响应头，且不触发重复唤醒任务

### Requirement: 基于实际获取卡型 `active_accelerator` 精准计费与配置显存
一旦运行时创建成功，墙钟 CU 计费、预算判断与远端 Worker 显存档位 SHALL 统一以 `active_accelerator` 为准，而非静态的首选 `accelerator`。

#### Scenario: 回退抢到低档卡后按实际卡型计费与启动
- **WHEN** 首选 `L4` 的端点回退并实际抢到 `T4` 运行时
- **THEN** 墙钟 CU 结算按 `T4` 费率（`1.96 CU/hr`）计算，远端 Worker 使用 `T4` 显存配置启动，且端点状态同时展示 `accelerator="L4"` 与 `active_accelerator="T4"`

### Requirement: 控制台可视化抢卡优先级编排与策略模板
Web 控制台 SHALL 在媒体工坊（Image Studio）与端点管理界面提供可视化的抢卡回退链编排面板，允许用户在创建端点或休眠态编辑端点时自由增删目标账号平台提供的 GPU 档位、调整优先级顺序、逐档独立开关 `high_mem`，并支持一键套用常用策略模板。

#### Scenario: 在画室创建或编辑休眠端点时自定义抢卡顺序与 High-RAM
- **WHEN** 具备端点管理权限的用户在画室抢卡设置抽屉中（或端点编辑弹窗中）添加 `G4`、`H100`、`A100`、`L4`，通过上移/下移调整顺序为 `G4(HM) -> H100(HM) -> A100(HM) -> L4(HM)` 并移除 `T4`，点击保存
- **THEN** 控制台校验 `CPU` 不允许启用 `high_mem` 且列表长度不超过 `8`，通过 `POST /api/v1/endpoints` 或 `PATCH /api/v1/endpoints/{id}` 持久化新的 `accelerator_fallback`（同步将首位设为首选 `accelerator`）与 `hunting_config`，刷新后顶部状态条与设置抽屉展示更新后的有序抢卡链

#### Scenario: 一键套用预设抢卡策略模板并按平台可用卡型自动过滤
- **WHEN** 用户在抢卡编排面板中选择「H3 / 大模型大卡」或「日常省钱画图」快捷模板
- **THEN** 面板自动按当前绑定账号所属 Provider 宣称的可用 GPU 列表过滤并填充对应有序回退链与推荐 `high_mem` 勾选，同时允许用户继续手动微调后再提交

#### Scenario: 运行中端点锁定抢卡顺序变更并展示清晰提示
- **WHEN** 用户打开处于 `warm`、`warming` 或 `hunting` 状态端点的抢卡配置面板
- **THEN** 控制台以只读方式展示当前有序回退链与实际命中卡型，并提示需先休眠/取消蹲卡后才能修改抢卡顺序与卡型档位

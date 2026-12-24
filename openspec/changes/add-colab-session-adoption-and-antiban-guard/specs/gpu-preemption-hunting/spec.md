# Spec Delta

## ADDED Requirements

### Requirement: 反滥用致命风控熔断（`outcome: 5`、快速 503 与 `HTTP 412`）
Colab 分配链路 SHALL 检测并区分 Google 机房排队 503 与账号级反滥用/并发槽拒绝信号；一旦检测到致命风控或并发槽满拒绝，系统 SHALL 立即中止抢卡而绝不重试，联动暂停该账号下所有正在蹲卡或自动重拉的端点，并发送高优先级 Telegram 告警。

#### Scenario: 检测到 `colab.log` 新增片段包含 `outcome: 5` 或封禁提示时立即全账号停手
- **WHEN** `colab new` 返回失败且本次调用新追加到 `colab.log` 的脱敏日志片段包含 `"outcome": 5`（或 `"suspected abusive"` / `"account has been blocked"`）
- **THEN** 系统将该错误识别为致命反滥用熔断（非瞬态缺卡），立即取消该账号下所有处于 `hunting` 或排队自愈中的端点，标记 `pause_reason="anti_abuse_guard"`，持久化脱敏告警原因，并触发高优先级 Telegram 告警通知

#### Scenario: 连续两次 `< 3s` 快速 HTTP 503 触发反滥用启发式熔断
- **WHEN** 同一账号在蹲卡过程中连续 `2` 次 `colab new` 在 `< 3.0s` 内快速返回 HTTP `503`（区别于约 `25–35s` 的正常机房排队超时）
- **THEN** 系统自动触发反滥用熔断并立即停止该账号下所有蹲卡任务，设置 `pause_reason="anti_abuse_guard"` 并发送 Telegram 告警

#### Scenario: `HTTP 412` 并发槽满拒绝立即中止蹲卡而不重试
- **WHEN** `colab new` 返回 `HTTP 412`（`TooManyAssignmentsError` / 并发运行时槽满）
- **THEN** 系统不再将其归类为可重试缺卡错误，而是立即中止当前蹲卡并在 `last_error` 中明确提示账号并发卡槽已满

### Requirement: 账号级持久化滑动窗口分配限频（防高频刷接口）
系统 SHALL 在账号维度持久化记录每一次真实的 `assign`（`colab new`）调用时间戳，并在发起下一次分配前强制执行跨端点的全局滑动窗口上限与最小调用间隔，防止多端点并发或连续蹲卡触发 Google 反滥用风控。

#### Scenario: 跨端点共享账号级小时与日限额（默认 10 次/小时、40 次/24 小时）
- **WHEN** 同一 Colab 账号下所有端点在过去 1 小时内累计真实 `assign` 次数达到 `10` 次（或过去 24 小时内达到 `40` 次）
- **THEN** 系统拒绝发起新的 `colab new` 分配请求，自动暂停正在蹲卡的端点并设置 `pause_reason="hunt_rate_limited"`，在状态详情与 Telegram 通知中告知下次解限冷却时间

#### Scenario: 同一账号两次 `assign` 调用之间强制保持最小冷却间隔
- **WHEN** 同一账号下任意两个端点（如 LLM 端点与开源画室）在 `30` 秒内先后尝试发起 `assign`
- **THEN** 后发起的分配请求必须等待账号级最小间距（`>= 30s`）或被限频保护，避免短时突发连续打击 `/tun/m/assign`

#### Scenario: 限频计数在控制面重启后保持连续且可在控制台查看
- **WHEN** 控制面容器重启后查询账号状态或继续蹲卡
- **THEN** 过去 1 小时与 24 小时内的 `assign` 记录仍从 SQLite 持久化表准确恢复，且 `GET /api/v1/accounts` 暴露当前 `assign_attempts_1h`、`assign_limit_1h`、`assign_attempts_24h`、`assign_limit_24h` 与下次可用时间供前端展示

### Requirement: 蹲卡与停机校验兼容外部浏览器会话共存
当账号上存在用户通过浏览器创建的未纳管外部会话（`local_name=None`）时，系统 SHALL 仅核实本端点关联的 `session_name` 或已知 `provider_runtime_id`，不得因其他无关浏览器会话存在而在蹲卡失败复核时误判泄漏或误冻结账号。

#### Scenario: 账号已有浏览器会话时另一端点蹲卡未命中不误冻结账号
- **WHEN** 账号上存在一个浏览器创建的外部会话（`local_name=None`），此时另一端点在 `hunting` 轮次全部返回确认无运行时的 `ProviderCapacityError`
- **THEN** 系统核实本轮尝试过的 `attempted_session_names` 均不存在泄漏后正常进入退避等待，不因外部浏览器会话存在而抛出未跟踪会话异常或冻结账号

## MODIFIED Requirements

### Requirement: 带防风控退避的后台 `hunting`（蹲卡）状态
当 `hunting_config.enabled` 为 `true` 且整轮回退链因瞬态缺卡全部失败时，端点 SHALL 转入 `state="hunting"`，启动有界后台退避重试循环，按默认保守的分钟级指数退避（默认 `[90, 180, 300, 600]` 秒）叠加 `±20%` 随机抖动等待后继续重试，直至成功抢到显卡、触发防封护栏/限频、被取消或达到最大蹲卡时长。

#### Scenario: 首轮缺卡后进入 `hunting` 并在后续轮次抢卡成功
- **WHEN** 第 1 轮所有候选卡型均返回瞬态缺卡错误且 `hunting_config.enabled=true`
- **THEN** 端点转入 `state="hunting"`，记录 `hunting_started_at`、`hunting_attempts`、`next_hunt_at` 与 `hunting_status_detail`，按配置退避步长（每步 `>= 60s`，默认 `[90, 180, 300, 600]s`）叠加 `±20%` 随机抖动等待后继续重试，抢到卡后转入 `warming -> warm` 并发送 `endpoint.state_changed` 通知

#### Scenario: 强制执行防风控参数下限与上限校验
- **WHEN** 调用方通过创建或编辑 API 提交 `inter_tier_cooldown_seconds < 10`（或 `> 120`）、任一 `round_backoff_seconds < 60`（或 `> 3600`）或 `max_duration_seconds > 14400`
- **THEN** API 返回 HTTP `422` 拒绝该蹲卡配置

#### Scenario: 既有数据库中的旧激进退避配置在运行时自动安全钳位
- **WHEN** 升级前持久化的历史端点在 SQLite 中仍保存了 `round_backoff_seconds=[15, 20, 30]` 或 `inter_tier_cooldown_seconds=5`
- **THEN** 控制面在加载与执行蹲卡时不会崩溃，且自动将单步退避钳位到 `>= 60s`、档位间隔钳位到 `>= 10s`

#### Scenario: 遇到鉴权或配额耗尽等非瞬态错误时立即中止蹲卡
- **WHEN** 蹲卡过程中 Provider 返回鉴权失败（`401`/`403`）、账号冻结、CU 配额耗尽、`HTTP 412` 或反滥用熔断（`outcome: 5` / 快速 503）错误
- **THEN** 蹲卡循环立即终止不再重试，将端点置为 `error` 或 `sleeping`（附带对应 `pause_reason`，如 `anti_abuse_guard`、`account_inactive`、`daily_budget`），并在 `last_error` 中记录脱敏后的错误原因

#### Scenario: 达到最大蹲卡时长后干净退出
- **WHEN** 后台蹲卡累计耗时达到 `hunting_config.max_duration_seconds` 仍未抢到显卡
- **THEN** 端点退出 `hunting`，转入 `sleeping` 并设置 `pause_reason="hunt_timeout"`，蹲卡期间记账为 `0 CU`，并发送 `endpoint.state_changed` 事件

### Requirement: 控制台可视化抢卡优先级编排与策略模板
Web 控制台 SHALL 在媒体工坊（Image Studio）与模型端点工作台（新建与编辑）均将可视化抢卡回退链编排面板作为一等核心流程，允许用户自由增删目标账号平台提供的 GPU 档位（区分 `A100 标准` 与 `A100 High-RAM`）、调整优先级顺序、独立配置防封安全范围内的切档间隔（`>= 10s`）与轮次退避（`>= 60s`，默认保号稳健预设 `90/180/300/600s`，移除激进 `15/20/30s` 预设）、一键套用面向对应场景的策略模板，并在运行态提供实时日志、零 CU 取消蹲卡、防封限频/风控状态提示及故障/冻结账号核查恢复操作。

#### Scenario: 在画室创建或编辑休眠端点时自定义抢卡顺序与 High-RAM
- **WHEN** 具备端点管理权限的用户在画室抢卡设置抽屉中（或模型端点新建/编辑工作台中）添加 `G4`、`H100`、`A100`、`L4`，通过上移/下移调整顺序为 `G4(HM) -> H100(HM) -> A100(HM) -> L4(HM)` 并移除 `T4`，点击保存
- **THEN** 控制台校验 `CPU` 不允许启用 `high_mem` 且列表长度不超过 `8`，通过 `POST /api/v1/endpoints` 或 `PATCH /api/v1/endpoints/{id}` 持久化新的 `accelerator_fallback`（同步将首位设为首选 `accelerator`）与符合防封下限的 `hunting_config`（切档间隔 `>= 10s`、轮次退避 `>= 60s`），不再展示与之冲突的独立 GPU 下拉框，刷新后界面展示更新后的有序抢卡链

#### Scenario: 在模型端点工作台直接编排抢卡阶梯、退避策略并查看每档显存适配
- **WHEN** 具备端点管理权限的用户在模型端点新建工作台输入自定义大模型并展开实时预检后，在主配置流中直接编排 `G4(HM) -> H100(HM) -> A100 标准 -> L4`、选择「保号推荐 (90/180/300/600s)」并点击「创建并立即抢卡启动」
- **THEN** 控制台在每一档位旁展示来自多卡预检矩阵的显存余量或 OOM 拦截徽章（支持一键移除不兼容档位），持久化完整 `accelerator_fallback` 与 `hunting_config`，并以 `wait=false` 立即发起后台抢卡且打开实时日志面板

#### Scenario: 一键套用预设抢卡策略模板并按平台可用卡型自动过滤
- **WHEN** 用户在模型端点工作台选择「轻量省钱」「中大卡均衡」或「旗舰大卡抢占」模板（或在画室选择「H3 / 大模型大卡」「日常省钱画图」快捷模板）
- **THEN** 面板自动按当前绑定账号所属 Provider 宣称的可用 GPU 列表（在模型端点工作台同时结合模型显存兼容性）过滤并填充对应有序回退链与推荐 `high_mem` 勾选，同时允许用户继续手动微调后再提交

#### Scenario: 运行中端点锁定抢卡顺序变更并展示清晰提示
- **WHEN** 用户打开处于 `warm`、`warming` 或 `hunting` 状态端点的抢卡配置面板
- **THEN** 控制台以只读方式展示当前有序回退链、实际命中卡型及实时抢卡/启动日志，提示需先休眠/取消蹲卡后才能修改抢卡顺序与卡型档位，并在 `hunting` 态提供零 CU 取消蹲卡按钮

#### Scenario: 故障或冻结状态端点提供核查恢复与账号解冻入口
- **WHEN** 用户查看处于 `error`/`stopping` 状态、因 `anti_abuse_guard`/`hunt_rate_limited` 暂停或绑定账号为 `frozen` 状态的模型端点
- **THEN** 控制台直接展示脱敏错误原因、风控冷却提示或「确认已停机并恢复」（`acknowledge-stopped`）/「解冻账号」恢复操作入口（依据操作者权限启用）

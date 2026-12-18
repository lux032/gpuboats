# Spec Delta

## ADDED Requirements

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

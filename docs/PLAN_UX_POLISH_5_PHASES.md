# Colab.casa 前端用户体验（UX）五阶段精细化改造方案（Pi Review 修正版 v1.1）

> **编制日期**：2026-12-13  
> **修订说明**：已完成独立 `pi-review`（`opencode-go/deepseek-v4.1-flash`，只读核对 `web/src/` 与 `src/colab_casa/`），全量吸收 1 项 P0、9 项 P1 与 9 项 P2 审查建议并修正契约错配与阶段依赖顺序。  
> **覆盖范围**：完整落地 Codex UX 评审的全部 **21 项建议（P0 × 7、P1 × 9、P2 × 5）**  
> **实施约束**：**不修改后端 API 契约**（完全复用现有 `/api/v1/providers`、`/api/v1/api-keys`、`/api/v1/jobs`、`/api/v1/jobs/{id}/logs?offset=...`），零模拟数据，每个 Phase 均在 `VM 291` 构建并通过 Playwright 实机验证。

---

## 1. 阶段依赖重排与总览（已消除跨阶段逆向依赖）

| Phase | 主题 | 覆盖评审项 | 核心交付目标 |
|---|---|---|---|
| **Phase 1** | 连接/作用域探测闭环与冷启动引导 | Codex P0 #1, #2 · P1 #8 · Pi P0-1, P1-6, P2-5 | 结构化 `ApiError`（兼容 FastAPI 422 `detail`）、五态连接机 + `admin` 作用域探测、启动期复核与运行期 401 回落、冷启动 3 步指引、账号登记与 OAuth 授权解耦 |
| **Phase 2** | 统一状态词表、快速开始容错与体检/契约对齐 | Codex P0 #3–#6 · P1 #9, #10, #12, #14 · Pi P1-3, P1-4, P1-7, P1-8, P1-9, P2-6 | 前移全量 12 种 `JobStatus` / 清理态 / 账号态中文化映射；修复体检卡死与用户选卡覆盖；时长/加速器/预算与后端硬门禁对齐；模板级输入隔离与扩展名校验；Stepper 真实完成态 |
| **Phase 3** | A2UI 冻结快照确认、草稿状态上提与内联错误 | Codex P1 #11, #13 · P2 #20 · Pi P1-2, P2-7, P2-9 | A2UI 确认全中文化 + 强制消费冻结 `ev.dataModel`；前移非敏感草稿上提至 `App` 层（解决 Phase 4 依赖）+ 持久化语言/主题；持久内联 `ErrorNotice`（轮询失败不清空上次成功数据） |
| **Phase 4** | 任务筛选、增量日志、产物闭环与模板级复用 | Codex P0 #7 · P2 #17, #18, #19 · Pi P1-1, P1-5, P2-1, P2-2 | 拆分 `JobInspectorDrawer`；终态（含 `unknown`）自动刷新产物（React Query v5 签名）；增量日志（切换重置 + 256KB 上限 + 终态停轮询 + 工具栏）；任务筛选/搜索；**模板级安全复用** |
| **Phase 5** | 无障碍、移动端适配与轻量化快捷键 | Codex P1 #15, #16 · P2 #21 · Pi P2-3, P2-8 | 真正 `<button>` 行操作、`useFocusTrap` 与焦点回退、`aria-current`/`aria-live`、移动端 36px 触控与卡片化任务列表、`prefers-reduced-motion`、轻量化安全快捷键（`/`、`?`、`r`） |

---

## 2. 分阶段详细设计（Pi Review 修正后）

### Phase 1：连接/作用域探测闭环与冷启动引导

**涉及文件**：`web/src/lib/api.ts`、`web/src/components/ConnectionModal.tsx`、`web/src/App.tsx`、`web/src/components/QuickStartView.tsx`、`web/src/lib/i18n.ts`

1. **结构化 `ApiError`（含 FastAPI Pydantic 422 兼容）**
   - 在 `web/src/lib/api.ts` 新增 `ApiError(message, { status, errorCode, fieldErrors, isNetworkError })`：
     - 解析后端 `ServiceError`（`{ error_code, message }`）；
     - 同步兼容 FastAPI 默认校验错误（`{ detail: [{ loc, msg, type }] }`）与 HTTP 413（单文件超 50MB 上限）映射为清晰中文提示。
2. **五态连接机 + 能力/作用域探测（Pi P0-1 & P1-6）**
   - 连接状态明确为：`disconnected` | `connecting` | `connected` | `auth_error` | `network_error`。
   - **探测逻辑**：验证 Key 时先请求 `GET /api/v1/providers`（`jobs:read`）；通过后再非阻塞探测 `GET /api/v1/api-keys`（`admin`）：
     - `providers` 返回 401 → `auth_error`（弹窗保留输入并提示“API Key 无效或已吊销”）；
     - `providers` 返回 403 → `auth_error`（提示“缺少 `jobs:read` 读取权限”）；
     - `providers` 网络异常 / 5xx → `network_error`（不清空 Key，支持重试）；
     - `providers` 通过但 `api-keys` 返回 403 → 连接状态仍为 `connected`，但标记 `hasAdminScope = false`；在“登记账号 / 解冻账号”区域显示只读提示：“当前 Key 缺少 `admin` 作用域，如需登记账号请使用 `.bootstrap_api_key` 重新连接”。
   - **启动期复核 & 运行期 401 回落**：刷新页面若从 `localStorage` 恢复 Key，初始态强制为 `connecting` 并立即探测；运行期任一请求遇 401 自动切回 `auth_error` 并执行 `qc.clear()`。
   - **凭证存储收口（Pi P2-3）**：明确保留“默认仅内存会话，显式勾选后写入 `localStorage`”，并在勾选框旁补充简短安全提示（“仅限个人受信任设备”）。
3. **冷启动 3 步指引 & 账号登记/授权解耦（Codex P0 #2, P1 #8 + Pi P2-5）**
   - 未连接首屏展示 3 步路线：**① 连接本地控制平面（明确标注同源 `/api/v1` 与 `.bootstrap_api_key` 路径） → ② 登记并完成账号授权 → ③ 运行零输入示例**。
   - 移除 `Google AI Ultra` 预设名称，改为中性占位 `My Colab Account`。
   - 登记 `colab` 账号后明确提示「账号记录已创建，尚未完成 Google OAuth 授权」，提供可一键复制的 `colab-casa accounts auth <id>` 命令与「刷新状态 / 同步余额」按钮。
   - `syncUsage` 保留后端返回的 `sampled_at` 与 `usage_rate_per_hr`，在账号页展示最近采样时间与陈旧提示（超 900s 标注“余额已陈旧，建议重新同步”）。

---

### Phase 2：统一状态词表、快速开始容错与体检/契约对齐

**涉及文件**：`web/src/lib/i18n.ts`、`web/src/components/ui/primitives.tsx`、`web/src/components/QuickStartView.tsx`、`web/src/App.tsx`

1. **全量 12 种后端状态与术语双语映射（前移至 Phase 2，Pi P1-9 & P2-6）**
   - 镜像后端 `src/colab_casa/models.py` 的全部 12 种 `JobStatus` 与 `TERMINAL_JOB_STATUSES`（`succeeded` / `failed` / `cancelled` / `interrupted` / `unknown`），补齐 `statusToTone` 与中英文标签（含 `stopping`、`cancel_requested`、`cleanup_unknown`、`auth_expired`、`frozen`）。
   - 为 `CU`、`量化`、`Artifact` 提供简短行内/悬浮释义。
2. **修复体检竞态与参数快照绑定（Codex P0 #5 + Pi P1-8）**
   - `invalidateEstimate()` 同步执行 `setEstimating(false)`，根除体检中改参导致按钮卡死的竞态。
   - 新增 `acceleratorTouched` 标记：仅在用户尚未手动切换 GPU 时才自动采纳 `recommended_accelerator`，否则仅高亮推荐项不静默覆盖用户选择。
   - 体检参数覆盖真实配置：`whisper-transcription` 按 `whisperSize` 映射对应参数量；`llm-eval-arena` 按模型 A/B 中较高显存需求者给出提示；参数变化后明确显示「未体检 / 体检已过期」徽章。
3. **启动前本地契约校验与预算硬门禁表述（Codex P0 #6 + Pi P1-3, P1-4）**
   - `QuickStartView` 接收已加载的 `templates: TemplateInfo[]`：
     - 时长输入上限动态取 `min(120, Math.floor(tpl.max_timeout_seconds / 60))`（不再硬编码 240 分钟触碰后端 `le=7200` 422）；
     - 加速器下拉选项取自 `Object.keys(tpl.estimated_cu_per_hour)`（防止选择模板未配置的卡型触发 422）。
   - 预算卡片分四项清晰呈现：① 按后端口径（`费率 × 超时时长`）计算的 **提交前估算消耗**；② **`max_cu_budget` 提交前硬性上限**（当 `估算消耗 > 上限` 时在确认区直接禁用启动并提示“请提高预算上限或缩短预计时长”）；③ **实际扣费说明**（以供应商实时计费为准）；④ **GPU 释放说明**（“任务结束后系统将自动尝试释放 GPU，请以释放审计状态为准”）。
4. **模板级输入隔离、格式预检与 Stepper 真实完成态（Codex P0 #3, #4, P1 #9, #10, #12 + Pi P1-7）**
   - 按 `template` 隔离输入文件状态（`inputsByTemplate`），切换模板自动隔离；上传中锁定启动按钮，上传失败或手改 Artifact ID 同步清除旧文件名并提供「清除」按钮。
   - 上传前按 `template.expected_inputs` 校验扩展名（如 `.jsonl` / `.mp3/.wav` / `.pdf`），不符则就地阻止并给出格式样例；若手工粘贴 Artifact ID，在确认卡上明示“手工填写的 ID 未经文件名预检，请确认格式匹配”。
   - Stepper 按真实完成态显示对勾；缺项就地内联提示并可定位；突出 `embedding-benchmark` 为「零输入推荐入门」，高级参数（量化/时长）支持折叠展开；步骤 3 仅绑定本次 `createdJobId`（未提交时不回退显示 `recentJobs[0]`），「创建新任务」区分“清空重来”与“沿用配置”。

---

### Phase 3：A2UI 冻结快照确认、草稿上提与内联错误

**涉及文件**：`web/src/components/A2UISurface.tsx`、`web/src/components/QuickStartView.tsx`、`web/src/App.tsx`

1. **A2UI 确认全中文化 + 强制消费冻结快照（Codex P1 #11 + Pi P2-7）**
   - `A2UISurface` 接收 `locale`，彻底本地化 `确认启动` / `返回修改` / `执行中...`。
   - 进入确认态时自动将焦点移至确认容器并带 `role="alert"`；数据变更导致待确认态自动撤销时显示内联提示「配置已变更，请重新核对后确认」。
   - 将 `minutes`、`whisperSize`、`ocrDpi`、`modelBId`、`accelerator`、`maxCu` 等完整提交字段纳入 `confirmSurface.dataModel`，`handleConfirmAction` 严格从冻结的 `ev.dataModel` 读取参数提交，杜绝“确认 A 提交 B”。
2. **前移非敏感草稿上提与偏好持久化（Codex P2 #20 + Pi P1-2）**
   - 将 `QuickStartDraft`（所选模板、模型、量化、时长、加速器、预算、步骤）提升至 `App` 层并同步至 `sessionStorage`，切换侧栏不丢表单，恢复草稿时提供「清空草稿」按钮（文件对象与凭证绝不持久化）。
   - `locale` 与 `dark` 持久化至 `localStorage`，刷新保持用户偏好。
3. **统一内联持久错误 & 轮询失败保护（Codex P1 #13 + Pi P2-9）**
   - Toast 仅用于成功反馈（4.5s 自动消失）；连接、上传、提交、操作失败以及 `jobsQ`/`runtimesQ`/`templatesQ` 查询失败均在对应区域展示可关闭、可一键复制详情的 `ErrorNotice`，且轮询失败时**保留上次成功数据**并标注“数据可能已过时”。

---

### Phase 4：任务筛选、增量日志、产物闭环与模板级复用

**涉及文件**：`web/src/lib/api.ts`、`web/src/components/JobInspectorDrawer.tsx`（新建）、`web/src/App.tsx`

1. **拆分 `JobInspectorDrawer.tsx` + 产物终态刷新与失败态（Codex P0 #7, P2 #19 + Pi P1-5, P1-9, P2-1）**
   - 监听 `selectedJob.status`：当进入后端完整终态集合（`succeeded` / `failed` / `cancelled` / `interrupted` / `unknown`）时，调用 React Query v5 对象签名 `qc.invalidateQueries({ queryKey: ['job-artifacts', selectedJobId] })` 自动刷新产物；非终态（含 `stopping`/`cancel_requested`）运行期 6s 低频刷新。
   - **增量日志**：以 `(jobId, apiKey)` 为键维护 `offset` 与缓冲，切换任务立即重置；`status ∈ TERMINAL` 且 `next_offset` 不再前进时自动停止轮询并显示“日志已结束（共 N 字节）”；前端缓冲上限 **256 KB**（超出折叠更早日志并提示）；提供「自动滚动」「暂停/继续」「关键词搜索」「一键复制」工具栏；日志/产物读取失败明确显示 `ErrorNotice` +「重试」按钮。
   - **产物升级**：友好格式化大小（`B` / `KB` / `MB`）、完整文件名悬浮提示、下载中状态与独立错误提示、文案准确标注“下载时执行 SHA-256 校验”。
2. **任务列表筛选、搜索与带宽控制（Codex P2 #17 + Pi P2-2）**
   - `listJobs(limit = 100)`（避免 200 条 × 4s 放大含 `script_content` 的响应体），设置 `refetchIntervalInBackground: false`（后台标签页暂停轮询）；满 100 条时显示范围提示。
   - 新增状态 / 账号 / 模板筛选、Job ID 关键词搜索，以及「最近更新于 HH:MM:SS」时间戳。
3. **安全的「模板级复制配置创建新任务」（Codex P2 #18 + Pi P1-1）**
   - 鉴于后端 `JobRecord.payload` 不存 `params` 且 `env_vars` 已脱敏，在不改后端契约前提下，明确实现为**模板级复用**：回填 `template_name`、`account_id`、`payload.accelerator`、`max_cu_budget`、`timeout_seconds`，参数区重置为模板默认值并生成全新 `idempotency_key`，跳转至「快速开始」顶部横幅明示「已复用任务模板与算力配置，具体模板参数已重置为默认值，请核对后重新体检并确认」。

---

### Phase 5：无障碍、移动端适配与轻量化快捷键

**涉及文件**：`web/src/components/ui/primitives.tsx`、`web/src/components/ConnectionModal.tsx`、`web/src/components/JobInspectorDrawer.tsx`、`web/src/App.tsx`、`web/src/index.css`

1. **无障碍与键盘路径（Codex P1 #15）**
   - 任务表行操作改为真正的 `<button>`（Job ID 与「查看详情」按钮），支持键盘 `Tab`/`Enter`。
   - 封装轻量 `useFocusTrap` 应用于 `ConnectionModal` 与 `JobInspectorDrawer`（`role="dialog" aria-modal="true"`、焦点循环、Escape 关闭、关闭后恢复焦点至触发元素）。
   - Stepper 补齐 `aria-current="step"`，通知区补齐 `aria-live="polite"`，所有无标签输入补齐可见标签或 `aria-label`。
2. **移动端触控与动效偏好（Codex P1 #16）**
   - 移动端（`< md`）高频按钮高度提升至 `h-9`（36px）、正文辅助字号 `>=12px`；任务列表在 `< md` 窄屏切换为可纵向扫描的卡片列表。
   - `web/src/index.css` 新增 `@media (prefers-reduced-motion: reduce)` 尊重系统减少动效偏好。
3. **轻量化可发现快捷键（Codex P2 #21 + Pi P2-8）**
   - 按 Pi 建议裁剪过度设计，首期仅提供高收益、零心智负担的快捷键：`/`（任务页聚焦搜索）、`r`（刷新当前数据）、`?`（打开快捷键说明弹窗）；输入框内严格屏蔽，计费与危险操作绝不设单键快捷键。

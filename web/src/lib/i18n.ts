export type Locale = 'zh' | 'en';

export const TERMINAL_JOB_STATUSES = new Set([
  'succeeded',
  'failed',
  'cancelled',
  'interrupted',
  'unknown',
]);

export const CANCELLABLE_JOB_STATUSES = new Set([
  'queued',
  'provisioning',
  'uploading',
  'running',
  'downloading',
]);

const JOB_STATUS_LABELS: Record<string, { zh: string; en: string }> = {
  queued: { zh: '排队中', en: 'Queued' },
  provisioning: { zh: '申请算力中', en: 'Provisioning' },
  uploading: { zh: '上传数据中', en: 'Uploading' },
  running: { zh: '计算运行中', en: 'Running' },
  downloading: { zh: '拉取产物中', en: 'Downloading' },
  stopping: { zh: '释放实例中', en: 'Stopping' },
  cancel_requested: { zh: '正在取消', en: 'Cancelling' },
  succeeded: { zh: '执行成功', en: 'Succeeded' },
  failed: { zh: '执行失败', en: 'Failed' },
  cancelled: { zh: '已取消', en: 'Cancelled' },
  interrupted: { zh: '异常中断', en: 'Interrupted' },
  unknown: { zh: '状态未知', en: 'Unknown' },
};

const CLEANUP_STATE_LABELS: Record<string, { zh: string; en: string }> = {
  none: { zh: '未申请', en: 'None' },
  pending: { zh: '待释放', en: 'Pending' },
  released: { zh: '已确认释放', en: 'Released' },
  cleanup_unknown: { zh: '释放状态未知（需核查）', en: 'Cleanup Unknown' },
  failed: { zh: '释放失败', en: 'Cleanup Failed' },
};

const ACCOUNT_STATUS_LABELS: Record<string, { zh: string; en: string }> = {
  active: { zh: '正常', en: 'Active' },
  frozen: { zh: '已冻结（需核查）', en: 'Frozen' },
  auth_expired: { zh: '授权已过期', en: 'Auth Expired' },
  disabled: { zh: '已禁用', en: 'Disabled' },
};

const RUNTIME_STATE_LABELS: Record<string, { zh: string; en: string }> = {
  creating: { zh: '创建中', en: 'Creating' },
  active: { zh: '运行中', en: 'Active' },
  stopping: { zh: '停止中', en: 'Stopping' },
  stopped: { zh: '已释放', en: 'Stopped' },
  unknown: { zh: '状态未知', en: 'Unknown' },
};

const ENDPOINT_STATE_LABELS: Record<string, { zh: string; en: string }> = {
  sleeping: { zh: '休眠中 (0 CU)', en: 'Sleeping (0 CU)' },
  warming: { zh: '冷启动中', en: 'Warming' },
  warm: { zh: '热态就绪', en: 'Warm' },
  stopping: { zh: '释放中', en: 'Stopping' },
  error: { zh: '异常', en: 'Error' },
};

export function formatEndpointState(state: string, locale: Locale): string {
  return ENDPOINT_STATE_LABELS[state]?.[locale] ?? state;
}

export function formatJobStatus(status: string, locale: Locale): string {
  return JOB_STATUS_LABELS[status]?.[locale] ?? status;
}

export function formatCleanupState(state: string, locale: Locale): string {
  return CLEANUP_STATE_LABELS[state]?.[locale] ?? state;
}

export function formatAccountStatus(status: string, locale: Locale): string {
  return ACCOUNT_STATUS_LABELS[status]?.[locale] ?? status;
}

export function formatRuntimeState(state: string, locale: Locale): string {
  return RUNTIME_STATE_LABELS[state]?.[locale] ?? state;
}

export const copy = {
  zh: {
    workspace: {
      name: '自托管工作空间',
      subtitle: '单写控制平面 · Local',
      groupWorkbench: '计算工作台',
      groupInfra: '基础设施',
    },
    nav: {
      quickstart: '快速开始',
      overview: '算力总览',
      endpoints: '模型端点',
      jobs: '计算任务',
      templates: '模型模板',
      runtimes: '运行实例',
      accounts: '账号与凭证',
      integrations: '接入集成',
    },
    titles: {
      quickstart: '快速开始',
      overview: '算力总览',
      endpoints: '按需模型端点',
      jobs: '计算任务',
      templates: '模型模板',
      runtimes: '运行实例',
      accounts: '账号与凭证',
      integrations: '接入集成',
    },
    subtitles: {
      quickstart: '选择计算模板，完成显存与 CU 预检并安全启动 GPU 任务',
      overview: '实时监控多算力源余额、实例生命周期与近期任务流',
      endpoints: 'Scale-to-Zero 按需推理端点（OpenAI / Cohere 兼容），空闲自动休眠归零消耗',
      jobs: '查看全部任务执行状态、脱敏日志、Checkpoint 与产物校验',
      templates: '浏览已加载的声明式模板清单并通过 A2UI 表单发起任务',
      runtimes: '追踪远端计算实例与释放审计，防止孤儿实例持续计费',
      accounts: '管理 Google Colab、SSH 与 RunPod 加密凭据账号及预算护栏',
      integrations: '管理受限 API Key、Webhook 异步回调与外部项目一键对接代码',
    },
    metrics: {
      balance: '可用 CU 余额',
      activeRuntimes: '活跃 GPU 实例',
      queueJobs: '运行 / 排队任务',
      providers: '已接入算力源',
      unavailable: '不可用',
      notConnected: '未连接',
    },
    terms: {
      cu: 'CU（Compute Units）：Google Colab 算力计费单位，T4 约 1.96 CU/小时，L4 约 4.82 CU/小时。',
      quant: '量化精度：压缩模型权重以节省显存，例如 AWQ 4-bit 可将 8B 模型显存降至约 7.5 GB。',
      artifact: 'Artifact（产物）：任务上传的输入数据或计算完成后自动回传并校验 SHA-256 的输出文件。',
    },
    auth: {
      title: '连接控制平面',
      desc: '输入 Bootstrap 或已签发的 Bearer API Key。所有算力与凭据操作均通过受保护的控制平面 API 执行。',
      placeholder: 'cc_xxxxxxxx_...',
      remember: '在此设备记住 API Key（不勾选则仅保留在当前内存会话）',
      connect: '验证并连接',
      connecting: '连接验证中',
      connected: '已连接',
      authError: '鉴权失败',
      networkError: '服务不可达',
      disconnected: '未连接',
      disconnect: '断开连接',
      manage: '连接配置',
    },
    actions: {
      refresh: '刷新',
      syncUsage: '同步余额',
      unfreeze: '核查并解冻',
      cancel: '取消任务',
      stop: '终止实例',
      download: '下载产物',
      inspect: '查看详情',
    },
    empty: {
      disconnectedTitle: '尚未连接到控制平面',
      disconnectedBody: '请点击右上角「未连接」按钮输入本地或远端控制平面的 Bearer API Key。',
      jobs: '暂无计算任务。可从「快速开始」或「模型模板」发起首个任务。',
      runtimes: '当前无活跃或历史实例，零闲置算力消耗。',
      accounts: '尚未登记任何算力账号。请在上方表单添加 Colab、SSH 或 RunPod 账号。',
      templates: '未检测到可用模板，请检查服务端 templates 目录配置。',
    },
  },
  en: {
    workspace: {
      name: 'Self-Hosted Workspace',
      subtitle: 'Single-Writer Control Plane',
      groupWorkbench: 'Workbench',
      groupInfra: 'Infrastructure',
    },
    nav: {
      quickstart: 'Quick Start',
      overview: 'Overview',
      endpoints: 'Endpoints',
      jobs: 'Jobs',
      templates: 'Templates',
      runtimes: 'Runtimes',
      accounts: 'Accounts',
      integrations: 'Integrations',
    },
    titles: {
      quickstart: 'Quick Start',
      overview: 'Compute Overview',
      endpoints: 'On-Demand Endpoints',
      jobs: 'Compute Jobs',
      templates: 'Model Templates',
      runtimes: 'Managed Runtimes',
      accounts: 'Accounts & Credentials',
      integrations: 'Integrations',
    },
    subtitles: {
      quickstart: 'Pick a recipe, run VRAM & CU preflight, and launch with auto-release',
      overview: 'Monitor available CU, active runtimes, and recent compute ledger',
      endpoints: 'Scale-to-Zero OpenAI/Cohere-compatible model endpoints with idle auto-sleep',
      jobs: 'Inspect job lifecycle, sanitized logs, checkpoints, and verified artifacts',
      templates: 'Browse declarative compute templates and dispatch via A2UI forms',
      runtimes: 'Audit remote compute sessions and verify clean GPU release',
      accounts: 'Manage Google Colab, SSH, and RunPod vault accounts and budgets',
      integrations: 'Manage scoped API keys, HMAC webhooks, and external integration snippets',
    },
    metrics: {
      balance: 'Available CU',
      activeRuntimes: 'Active GPU Instances',
      queueJobs: 'Running / Queued',
      providers: 'Providers',
      unavailable: 'Unavailable',
      notConnected: 'Disconnected',
    },
    terms: {
      cu: 'CU (Compute Units): Google Colab metering unit (~1.96 CU/hr on T4, ~4.82 CU/hr on L4).',
      quant: 'Quantization: Compresses model weights to save VRAM (e.g. AWQ 4-bit fits 8B models in ~7.5 GB).',
      artifact: 'Artifact: Uploaded input dataset or job output file verified via SHA-256 on download.',
    },
    auth: {
      title: 'Connect Control Plane',
      desc: 'Authenticate with your Bootstrap or scoped Bearer API key. All operations execute through the Control Plane API.',
      placeholder: 'cc_xxxxxxxx_...',
      remember: 'Remember API key on this device (unchecked = memory-only session)',
      connect: 'Verify & Connect',
      connecting: 'Connecting',
      connected: 'Connected',
      authError: 'Auth Error',
      networkError: 'Unreachable',
      disconnected: 'Disconnected',
      disconnect: 'Disconnect',
      manage: 'Connection',
    },
    actions: {
      refresh: 'Refresh',
      syncUsage: 'Sync Balance',
      unfreeze: 'Verify & Unfreeze',
      cancel: 'Cancel Job',
      stop: 'Stop Runtime',
      download: 'Download',
      inspect: 'Inspect',
    },
    empty: {
      disconnectedTitle: 'Control Plane Not Connected',
      disconnectedBody: 'Click the connection status badge in the top bar to authenticate with your Bearer API Key.',
      jobs: 'No compute jobs yet. Launch your first workload from Quick Start or Templates.',
      runtimes: 'No active or recorded runtimes. Zero idle compute burn.',
      accounts: 'No compute accounts registered yet. Add a Colab, SSH, or RunPod account above.',
      templates: 'No templates loaded. Verify the server templates directory.',
    },
  },
} as const;

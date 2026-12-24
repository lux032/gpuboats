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
  active: { zh: '占用中', en: 'Active' },
  pending: { zh: '待释放', en: 'Pending' },
  cleanup_pending: { zh: '待确认释放', en: 'Cleanup Pending' },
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
  orphan: { zh: '孤儿实例（需核查）', en: 'Orphan' },
  unknown: { zh: '状态未知', en: 'Unknown' },
};

const ENDPOINT_STATE_LABELS: Record<string, { zh: string; en: string }> = {
  sleeping: { zh: '休眠中 (0 CU)', en: 'Sleeping (0 CU)' },
  hunting: { zh: '抢卡蹲守中', en: 'Hunting GPU' },
  warming: { zh: '冷启动中', en: 'Warming' },
  warm: { zh: '热态就绪', en: 'Warm' },
  draining: { zh: '排空释放中', en: 'Draining' },
  stopping: { zh: '释放中', en: 'Stopping' },
  error: { zh: '异常', en: 'Error' },
};

export function formatEndpointState(state: string, locale: Locale): string {
  return ENDPOINT_STATE_LABELS[state]?.[locale] ?? state;
}

const PAUSE_REASON_LABELS: Record<string, { zh: string; en: string }> = {
  manual: { zh: '手动暂停', en: 'Manually Paused' },
  daily_budget: { zh: '日 CU 熔断暂停', en: 'Daily Budget Paused' },
  monthly_budget: { zh: '月 CU 熔断暂停', en: 'Monthly Budget Paused' },
  kill_switch: { zh: 'GPU 熔断开关暂停', en: 'Kill-Switch Paused' },
  self_heal_exhausted: { zh: '自愈 3 次失败已暂停', en: 'Self-Heal Exhausted' },
  account_inactive: { zh: '账号异常已暂停', en: 'Account Inactive' },
  hunt_timeout: { zh: '蹲卡超时已退出 (0 CU)', en: 'Hunt Timed Out (0 CU)' },
  anti_abuse_guard: { zh: '反滥用防封熔断已停手', en: 'Anti-Abuse Guard Halted' },
  hunt_rate_limited: { zh: '防封限频暂停蹲卡', en: 'Assign Rate-Limit Paused' },
};

export function formatEndpointPauseReason(reason: string | null | undefined, locale: Locale): string {
  if (!reason) return '';
  return PAUSE_REASON_LABELS[reason]?.[locale] ?? reason;
}

const VERIFICATION_STATUS_LABELS: Record<string, { zh: string; en: string }> = {
  verified: { zh: '已实测', en: 'Verified' },
  theoretical: { zh: '理论兼容', en: 'Theoretical' },
  risky: { zh: '试部署风险', en: 'Risky Trial' },
  incompatible: { zh: '不兼容', en: 'Incompatible' },
};

export function formatVerificationStatus(status: string | null | undefined, locale: Locale): string {
  if (!status) return '';
  return VERIFICATION_STATUS_LABELS[status]?.[locale] ?? status;
}

const T4_TIER_LABELS: Record<string, { zh: string; en: string }> = {
  speed: { zh: '极速优先', en: 'Speed' },
  balanced: { zh: '均衡优先', en: 'Balanced' },
  quality: { zh: '质量优先', en: 'Quality' },
  extreme: { zh: '极限部署', en: 'Extreme' },
};

export function formatT4StrategyTier(tier: string, locale: Locale): string {
  return T4_TIER_LABELS[tier]?.[locale] ?? tier;
}

const ENGINE_LABELS: Record<string, { zh: string; en: string }> = {
  auto: { zh: '自动路由 (auto)', en: 'Auto Route (auto)' },
  llamacpp: { zh: 'llama.cpp (GGUF CUDA)', en: 'llama.cpp (GGUF CUDA)' },
  vllm: { zh: 'vLLM (SafeTensors/AWQ/GPTQ)', en: 'vLLM (SafeTensors/AWQ/GPTQ)' },
  'sentence-transformers': { zh: 'SentenceTransformers', en: 'SentenceTransformers' },
  tgi: { zh: 'TGI', en: 'TGI' },
};

export function formatEngineLabel(engine: string | null | undefined, locale: Locale): string {
  if (!engine) return '';
  return ENGINE_LABELS[engine]?.[locale] ?? engine;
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
      studio: '创意工坊',
      overview: '算力总览',
      endpoints: '模型端点',
      jobs: '计算任务',
      runtimes: '运行实例',
      accounts: '算力平台',
      integrations: '接入集成',
      security: '团队与安全',
    },
    titles: {
      quickstart: '快速开始',
      studio: '创意工坊',
      overview: '算力总览',
      endpoints: '模型端点',
      jobs: '计算任务',
      runtimes: '运行实例',
      accounts: '算力平台',
      integrations: '接入集成',
      security: '团队与安全',
    },
    subtitles: {
      quickstart: '选择模型或计算场景，完成显存与 CU 预检并安全启动 GPU 任务',
      studio: '暗房看片台 · 独立算力引擎与定时抢卡（MiniMax H3-Image / 多图修图 / 自定义模型 & LoRA）',
      overview: '实时监控多算力源余额、实例生命周期与近期任务流',
      endpoints: '模型 API 部署工作台（OpenAI / Cohere 兼容）：多卡显存预检、阶梯自动抢卡、统一休眠保卡与实时部署日志',
      jobs: '查看全部任务执行状态、脱敏日志、Checkpoint 与产物校验',
      runtimes: '追踪远端计算实例与释放审计，防止孤儿实例持续计费',
      accounts: '统一管理已接入的算力平台账号、实时余额与本地加密授权凭据',
      integrations: '管理受限 API Key、Webhook 异步回调与外部项目一键对接代码',
      security: '管理登录密码、活跃会话与团队成员权限',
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
      placeholder: 'gb_xxxxxxxx_...',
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
      jobs: '暂无计算任务。可从「快速开始」选择开源模型或场景发起首个任务。',
      runtimes: '当前无活跃或历史实例，零闲置算力消耗。',
      accounts: '尚未接入任何算力平台。请在「接入新平台」中按 3 步完成授权登记。',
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
      studio: 'Media Studio',
      overview: 'Overview',
      endpoints: 'Endpoints',
      jobs: 'Jobs',
      runtimes: 'Runtimes',
      accounts: 'Platforms',
      integrations: 'Integrations',
      security: 'Team & Security',
    },
    titles: {
      quickstart: 'Quick Start',
      studio: 'Media Studio',
      overview: 'Compute Overview',
      endpoints: 'On-Demand Endpoints',
      jobs: 'Compute Jobs',
      runtimes: 'Managed Runtimes',
      accounts: 'Compute Platforms',
      integrations: 'Integrations',
      security: 'Team & Security',
    },
    subtitles: {
      quickstart: 'Pick a model or recipe, run VRAM & CU preflight, and launch with auto-release',
      studio: 'Darkroom light table with decoupled GPU engine & scheduled hunting (MiniMax H3-Image / custom models & LoRAs)',
      overview: 'Monitor available CU, active runtimes, and recent compute ledger',
      endpoints: 'OpenAI/Cohere-compatible model endpoints with multi-GPU preflight, hunting ladders, keep-GPU sleep & live logs',
      jobs: 'Inspect job lifecycle, sanitized logs, checkpoints, and verified artifacts',
      runtimes: 'Audit remote compute sessions and verify clean GPU release',
      accounts: 'Manage connected compute platform accounts, live balances, and encrypted Vault credentials',
      integrations: 'Manage scoped API keys, HMAC webhooks, and external integration snippets',
      security: 'Manage account password, active sessions, and team RBAC',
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
      placeholder: 'gb_xxxxxxxx_...',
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
      jobs: 'No compute jobs yet. Launch your first workload from Quick Start.',
      runtimes: 'No active or recorded runtimes. Zero idle compute burn.',
      accounts: 'No compute accounts registered yet. Add a Colab, SSH, or RunPod account above.',
    },
  },
} as const;

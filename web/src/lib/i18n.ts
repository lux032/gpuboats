export type Locale = 'zh' | 'en';

export const copy = {
  zh: {
    nav: {
      overview: '总览',
      templates: '模型模板',
      jobs: '计算任务',
      runtimes: '运行实例',
      accounts: '账号与凭证',
    },
    titles: {
      overview: '算力总览',
      templates: '声明式模型模板',
      jobs: '任务账本',
      runtimes: '远端运行实例',
      accounts: '账号与预算治理',
    },
    metrics: {
      balance: '可用算力余额',
      activeRuntimes: '活跃实例',
      succeededJobs: '已完成任务',
      guardrail: '安全护栏',
    },
    auth: {
      placeholder: '输入 Bearer API Key 连接控制平面',
      connect: '连接控制平面',
      connected: '已连接',
      disconnect: '断开',
    },
    actions: {
      refresh: '刷新',
      syncUsage: '同步余额',
      unfreeze: '核查并解冻',
      cancel: '取消并释放',
      stop: '终止实例',
      download: '下载产物',
    },
    empty: {
      jobs: '暂无计算任务。可从右侧 A2UI 面板或「模型模板」一键发起。',
      runtimes: '当前无登记实例，零闲置算力消耗。',
      accounts: '尚未登记 Google Colab 账号。',
    },
  },
  en: {
    nav: {
      overview: 'Overview',
      templates: 'Templates',
      jobs: 'Jobs',
      runtimes: 'Runtimes',
      accounts: 'Accounts',
    },
    titles: {
      overview: 'Compute Overview',
      templates: 'Declarative Templates',
      jobs: 'Job Ledger',
      runtimes: 'Managed Runtimes',
      accounts: 'Accounts & Guardrails',
    },
    metrics: {
      balance: 'Available Balance',
      activeRuntimes: 'Active Runtimes',
      succeededJobs: 'Completed Jobs',
      guardrail: 'Safety Guardrail',
    },
    auth: {
      placeholder: 'Enter Bearer API Key to connect Control Plane',
      connect: 'Connect',
      connected: 'Connected',
      disconnect: 'Disconnect',
    },
    actions: {
      refresh: 'Refresh',
      syncUsage: 'Sync Balance',
      unfreeze: 'Verify & Unfreeze',
      cancel: 'Cancel & Release',
      stop: 'Stop Runtime',
      download: 'Download',
    },
    empty: {
      jobs: 'No compute jobs yet. Launch from the A2UI surface or Templates.',
      runtimes: 'No active runtimes. Zero idle CU burn.',
      accounts: 'No Google Colab accounts registered.',
    },
  },
} as const;

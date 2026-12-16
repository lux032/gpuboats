export interface DocNavItem {
  slug: string; // '' for overview index
  chapter: string;
  titleEn: string;
  titleZh: string;
  summaryEn: string;
  summaryZh: string;
  group: 'getting-started' | 'core-workflows' | 'operations';
}

export const DOC_GROUPS: Array<{
  id: DocNavItem['group'];
  labelEn: string;
  labelZh: string;
}> = [
  { id: 'getting-started', labelEn: 'Getting Started', labelZh: '快速上手' },
  { id: 'core-workflows', labelEn: 'Core Workflows', labelZh: '核心工作流' },
  { id: 'operations', labelEn: 'Reference & Security', labelZh: '参考与运维安全' },
];

export const DOC_NAV_ITEMS: DocNavItem[] = [
  {
    slug: '',
    chapter: '00',
    titleEn: 'Overview',
    titleZh: '文档总览',
    summaryEn: '3-minute architecture tour and recommended setup paths.',
    summaryZh: '3 分钟了解 GPU.Boats 架构定位与推荐上手路径。',
    group: 'getting-started',
  },
  {
    slug: 'installation',
    chapter: '01',
    titleEn: 'Installation & Setup',
    titleZh: '安装部署与初始化',
    summaryEn: 'Docker Compose + Caddy TLS 1.3 PQC or Zero-Docker uv quickstart.',
    summaryZh: 'Docker Compose 生产部署（含 Caddy 抗量子 TLS）与本机 Zero-Docker 启动。',
    group: 'getting-started',
  },
  {
    slug: 'compute-platforms',
    chapter: '02',
    titleEn: 'Compute Platforms',
    titleZh: '7 大算力平台接入',
    summaryEn: 'Connect Google Colab, CompShare, AutoDL, Modal, RunPod, Kaggle, and SSH.',
    summaryZh: '配置 Google Colab、优云智算、AutoDL、Kaggle、Modal、RunPod 与 SSH 主机。',
    group: 'getting-started',
  },
  {
    slug: 'quick-start',
    chapter: '03',
    titleEn: 'Quick Start & 66 Models',
    titleZh: '快速开始与 66 款模型',
    summaryEn: 'Run 66 open-source models and 15 templates with VRAM & CU preflight checks.',
    summaryZh: '3 步跑通 66 款开源模型与 15 套批处理/评测模板，享显存体检与 15 分钟 CU 预估。',
    group: 'core-workflows',
  },
  {
    slug: 'model-endpoints',
    chapter: '04',
    titleEn: 'Scale-to-Zero Endpoints',
    titleZh: '按需模型端点',
    summaryEn: 'Serve OpenAI Chat/Embedding & Cohere Rerank APIs that sleep to 0 CU.',
    summaryZh: '一句话发布标准 Chat / Embedding / Rerank 接口，闲置归零、请求自动唤醒。',
    group: 'core-workflows',
  },
  {
    slug: 'integrations-mcp',
    chapter: '05',
    titleEn: 'Integrations, MCP & CLI',
    titleZh: '外部接入、MCP 与 CLI',
    summaryEn: 'Scoped API keys, FastMCP 4 for AI coding agents, Webhooks, and CLI.',
    summaryZh: '签发最小权限密钥、配置 Antigravity / Claude Code MCP、Webhook 验签与 CLI。',
    group: 'core-workflows',
  },
  {
    slug: 'team-security',
    chapter: '06',
    titleEn: 'Teams, S3 & Recovery',
    titleZh: '团队 RBAC、存储与恢复',
    summaryEn: '2-tier RBAC, S3/R2 artifact storage, SQLite WAL backups, and offline reset.',
    summaryZh: '2 级成员权限、S3/R2 产物存储、`/data` 备份红线与离线密码恢复。',
    group: 'operations',
  },
  {
    slug: 'api-sdk',
    chapter: '07',
    titleEn: 'API & SDK Reference',
    titleZh: 'API 与 SDK 速查',
    summaryEn: 'Zero-dependency Python & TypeScript clients, endpoints, and 503 retry contract.',
    summaryZh: '零依赖 Python / TypeScript 客户端用法、核心接口契约与 503 唤醒重试规范。',
    group: 'operations',
  },
  {
    slug: 'security-architecture',
    chapter: '08',
    titleEn: 'Security Architecture',
    titleZh: '安全架构与威胁模型',
    summaryEn: 'AES-256-GCM tmpfs Vault, self-hosted ALTCHA PoW, SSRF pinning, and fail-closed cleanup.',
    summaryZh: 'AES-256-GCM 密库、自托管 ALTCHA PoW、SSRF 钉扎与防孤儿计费回收机制。',
    group: 'operations',
  },
];

export function docUrl(lang: 'en' | 'zh', slug: string): string {
  const prefix = lang === 'zh' ? '/zh/docs/' : '/docs/';
  return slug ? `${prefix}${slug}/` : prefix;
}

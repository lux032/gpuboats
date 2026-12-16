export type Lang = 'en' | 'zh';

export const GITHUB_REPO_URL = 'https://github.com/web-casa/gpuboats';
export const SITE_ORIGIN = 'https://gpu.boats';

export function localizePath(lang: Lang, path: string): string {
  const clean = path.startsWith('/') ? path : `/${path}`;
  if (lang === 'en') {
    return clean.endsWith('/') ? clean : `${clean}/`;
  }
  if (clean === '/') return '/zh/';
  const normalized = clean.endsWith('/') ? clean : `${clean}/`;
  return `/zh${normalized}`;
}

export function switchLangUrl(currentPath: string, targetLang: Lang): string {
  const normalized = currentPath.endsWith('/') ? currentPath : `${currentPath}/`;
  if (targetLang === 'zh') {
    if (normalized.startsWith('/zh/')) return normalized;
    return normalized === '/' ? '/zh/' : `/zh${normalized}`;
  }
  if (normalized === '/zh/') return '/';
  if (normalized.startsWith('/zh/')) return normalized.slice(3);
  return normalized;
}

export const CATEGORY_META: Record<
  'all' | 'llm' | 'rag' | 'translation' | 'ocr_vision' | 'realtime_omni' | 'image' | 'audio' | 'media',
  { en: string; zh: string }
> = {
  all: { en: 'All Models', zh: '全部模型' },
  llm: { en: 'LLM & Agents', zh: '通用 Agent' },
  rag: { en: 'Embedding & Rerank', zh: '向量精排' },
  translation: { en: 'Translation', zh: '专业翻译' },
  ocr_vision: { en: 'OCR & Vision', zh: 'OCR 视觉' },
  realtime_omni: { en: 'Realtime Omni', zh: '实时多模态' },
  image: { en: 'Image & Design', zh: '设计生图' },
  audio: { en: 'Speech & TTS', zh: '语音转写' },
  media: { en: 'Music & Video', zh: '音视频生成' },
};

export const UI_COPY = {
  en: {
    brandTagline: 'Self-hosted GPU compute control plane',
    nav: {
      features: 'Features',
      platforms: 'Platforms',
      calculator: 'VRAM Check',
      models: '66 Models',
      docs: 'Docs',
      search: 'Search',
      searchPlaceholder: 'Search docs, commands, or 66 models…',
      github: 'GitHub',
      getStarted: 'Get Started',
    },
    hero: {
      title: 'Stop wasting idle GPU quotas. Serve any model on demand.',
      subtitle:
        'A lightweight, single-writer self-hosted control plane unifying Google Colab Compute Units, CompShare, AutoDL, Modal, RunPod, Kaggle, and SSH GPUs—with VRAM preflight checks, Scale-to-Zero OpenAI/Cohere endpoints, and native FastMCP 4.',
      ctaPrimary: 'Read Quickstart Docs',
      ctaSecondary: 'Explore 66 Models',
      tabDocker: 'Docker Compose (Production)',
      tabZeroDocker: 'Zero-Docker (5-min Local)',
      copied: 'Copied',
      copy: 'Copy',
      proofLine: 'Single binary + SQLite WAL · Zero Kubernetes · MIT License · Zero third-party trackers',
      captionLight: 'Live console — Calm Studio Paper light mode (captured from real QA instance)',
      captionDark: 'Live console — Calm Midnight dark mode (captured from real QA instance)',
    },
    platformsSection: {
      title: 'Seven compute clouds, one encrypted control plane',
      subtitle:
        'Every credential is sealed with AES-256-GCM at rest and materialized briefly in /dev/shm tmpfs only during invocation. No shared passwords, no orphaned billing.',
      colPlatform: 'Platform',
      colRegion: 'Region / Fit',
      colGpus: 'Accelerators',
      colEndpoints: 'Scale-to-Zero API',
      colSecurity: 'Credential Isolation',
      yes: 'Supported',
      batchOnly: 'Batch Only',
    },
    calculatorSection: {
      title: 'Check VRAM & 15-minute CU cost before spinning up a GPU',
      subtitle:
        'Powered by the exact same estimator logic built into the GPU.Boats backend—including KV cache math, tiered MoE offload, and automatic T4 FP8/BF16 Tensor Core architecture guards.',
      openFullCatalog: 'Browse full 66-model directory',
    },
    workflowsSection: {
      title: 'Built for solo builders, indie teams, and AI coding agents',
      subtitle:
        'No YAML sprawl, no Kubernetes cluster, and no overnight billing surprises. Every workflow enforces fail-closed cleanup and SHA-256 artifact tracking.',
      items: [
        {
          id: 'quickstart',
          title: '3-step Quick Start with automatic release to 0 CU',
          body: 'Pick from 66 curated models or 15 declarative templates. GPU.Boats runs a live VRAM & CU preflight check, sets hard budget guardrails, streams secret-sanitized logs, verifies output SHA-256 checksums, and stops the remote GPU automatically on completion or failure.',
          points: [
            '15-minute reference CU badge on every model row',
            'Hard daily & monthly CU caps enforced atomically in SQLite WAL',
            'Automatic secret scrubbing before a single byte hits disk',
          ],
          img: '/screenshots/en/03-vram-cu-preflight.png',
          imgAlt: 'GPU.Boats 3-step quick start with VRAM and CU preflight check',
          linkText: 'Quick Start guide',
          linkHref: '/docs/quick-start/',
        },
        {
          id: 'endpoints',
          title: 'Scale-to-Zero OpenAI & Cohere endpoints',
          body: 'Cloud notebooks and ephemeral pods were never meant to sit idle 24/7. Deploy EmbeddingGemma 2, Jina Reranker v3.5, Hy-MT3, or Qwen3.8 as standard API endpoints: idle GPUs sleep to 0 CU, incoming requests wake the worker automatically, and drop-in SDKs handle 503 wake retries transparently.',
          points: [
            'OpenAI-compatible /embeddings and /chat/completions + Cohere /rerank',
            '3-failure worker health circuit breaker drains stuck runtimes to 0 CU',
            'Zero-dependency Python & TypeScript SDKs with strict redirect blocking',
          ],
          img: '/screenshots/en/04-endpoints-active-code.png',
          imgAlt: 'GPU.Boats Scale-to-Zero model endpoint with live playground and SDK code',
          linkText: 'Model Endpoints guide',
          linkHref: '/docs/model-endpoints/',
        },
        {
          id: 'mcp-security',
          title: 'Native FastMCP 4 & defense-in-depth self-hosting',
          body: 'Give Antigravity, Claude Code, Codex, or OpenCode scoped GPU tools over stateless stdio MCP without ever exposing your cloud tokens. Protect team access with Argon2id passwords, self-hosted ALTCHA SHA-256 PoW, 2-tier RBAC, HMAC-SHA256 webhooks, and Caddy TLS 1.3 PQC.',
          points: [
            'Stateless FastMCP 4 forwarding server via scoped API keys',
            'Zero third-party CAPTCHA: local Web Worker ALTCHA proof-of-work',
            'Caddy TLS 1.3 preferring post-quantum X25519MLKEM768 key exchange',
          ],
          img: '/screenshots/en/05-mcp-and-keys.png',
          imgAlt: 'GPU.Boats FastMCP 4 integration and scoped API key management',
          linkText: 'Security & MCP docs',
          linkHref: '/docs/security-architecture/',
        },
      ],
    },
    sdkSection: {
      title: 'Drop into your existing app or AI agent in minutes',
      subtitle:
        'Standard REST endpoints backed by single-file zero-dependency SDKs that automatically retry HTTP 503 cold wakes, cap response sizes, and block 3xx Bearer token leaks.',
      docsLink: 'Full API & SDK Reference',
    },
    catalogPreview: {
      title: '66 curated open-source models, ready out of the box',
      subtitle:
        'Filter across 8 categories—from 740M multimodal embeddings on T4 and real-time omni-modal interaction models to tiered 35B MoE inference.',
      viewAll: 'Open full 66-model catalog & calculator',
    },
    deployCta: {
      title: 'Self-host on a 2 GB VPS or try locally in 5 minutes',
      subtitle:
        'SQLite WAL single-writer architecture means zero external databases, zero message queues, and clean backups in a single /data directory.',
      dockerTitle: 'Production: Docker Compose + Caddy PQC',
      dockerDesc: 'Automatic Let’s Encrypt TLS 1.3 (X25519MLKEM768), non-root UID 10001, /dev/shm tmpfs vault isolation.',
      localTitle: 'Local Trial: Zero-Docker uv launcher',
      localDesc: 'Start Control Plane + Web UI with one command. Add --provider-mode mock to explore every feature at 0 CU.',
      readInstall: 'Full installation guide',
      starGithub: 'Star on GitHub',
    },
    footer: {
      colProduct: 'Product',
      colDocs: 'Documentation',
      colResources: 'Open Source',
      license: 'Released under the MIT License. Built for developers who own their compute.',
    },
    docsUi: {
      onThisPage: 'On this page',
      previous: 'Previous',
      next: 'Next',
      editOnGithub: 'View source on GitHub',
      tocEmpty: 'Overview',
      menuToggle: 'Chapters',
      copyCode: 'Copy',
      copiedCode: 'Copied',
    },
  },
  zh: {
    brandTagline: '自托管 GPU 算力编排与按需模型控制平面',
    nav: {
      features: '核心能力',
      platforms: '算力平台',
      calculator: '显存体检',
      models: '66 款模型库',
      docs: '文档中心',
      search: '搜索',
      searchPlaceholder: '搜索文档章节、命令或 66 款模型…',
      github: 'GitHub',
      getStarted: '立即开始',
    },
    hero: {
      title: '不再浪费闲置 GPU 额度，按需拉起任意开源模型。',
      subtitle:
        '轻量级单写自托管控制平面，统一纳管 Google Colab、优云智算、AutoDL、Modal、RunPod、Kaggle 与自有 SSH 节点——内置显存与 15 分钟 CU 体检、Scale-to-Zero 标准 API 端点及原生 FastMCP 4 工具服务。',
      ctaPrimary: '阅读上手文档',
      ctaSecondary: '浏览 66 款模型库',
      tabDocker: 'Docker Compose（生产推荐）',
      tabZeroDocker: 'Zero-Docker（5 分钟本机体验）',
      copied: '已复制',
      copy: '复制',
      proofLine: '单写 SQLite WAL · 零 Kubernetes / Redis · MIT 开源 · 零第三方追踪',
      captionLight: '控制台实拍 — Calm Studio Paper 浅色模式（真实 QA 验收环境截图）',
      captionDark: '控制台实拍 — Calm Midnight 深色模式（真实 QA 验收环境截图）',
    },
    platformsSection: {
      title: '7 大国内外算力平台，一套加密控制平面统一纳管',
      subtitle:
        '全部平台凭据均以 AES-256-GCM 静态加密，仅在调用瞬间于内存盘 /dev/shm 临时解密并立即擦除；任务完成自动停止并核验远端实例归零。',
      colPlatform: '算力平台',
      colRegion: '网络与定位',
      colGpus: '支持加速卡',
      colEndpoints: '按需模型端点',
      colSecurity: '凭证隔离机制',
      yes: '支持',
      batchOnly: '仅批处理',
    },
    calculatorSection: {
      title: '开机之前，先做显存安全体检与 15 分钟 CU 试算',
      subtitle:
        '与 GPU.Boats 后端完全一致的估算公式——精确计入权重精度、KV Cache、MoE 分层卸载与 T4 原生 FP8/BF16 架构拦截，彻底告别开错卡 OOM。',
      openFullCatalog: '进入完整 66 款模型库与体检页',
    },
    workflowsSection: {
      title: '为个人开发者、小型团队与 AI 编程助手而生',
      subtitle:
        '拒绝繁琐的容器编排与整夜忘关机账单。每条链路均内置 fail-closed 释放保护、日志落盘前脱敏与产物 SHA-256 校验。',
      items: [
        {
          id: 'quickstart',
          title: '3 步快速开始，任务跑完自动归零 0 CU',
          body: '内置 66 款热门开源模型与 15 套声明式批处理/评测模板。启动前自动完成显存与 15 分钟 CU 体检，实时流式展示脱敏日志与产物校验和，任务结束或取消时自动停机并复核确认。',
          points: [
            '每款模型直观标注推荐卡型与 15 分钟参考 CU 消耗',
            'SQLite WAL 原子级每日/每月 CU 硬上限，超额自动熔断',
            '所有子进程输出经 LogSanitizer 内存过滤后再写盘',
          ],
          img: '/screenshots/zh/03-vram-cu-preflight.png',
          imgAlt: 'GPU.Boats 3 步快速开始与显存及 CU 体检界面实拍',
          linkText: '查看快速开始文档',
          linkHref: '/zh/docs/quick-start/',
        },
        {
          id: 'endpoints',
          title: 'Scale-to-Zero 按需模型端点，兼容 OpenAI / Cohere',
          body: 'Colab 与云端按量实例不适合 24 小时空转。一句话将 EmbeddingGemma 2、Jina Reranker v3.5、Hy-MT3 或 Qwen3.8 发布为标准 API：闲置自动休眠至 0 CU，请求到达自动唤醒，配套零依赖 SDK 自动处理 503 唤醒等待。',
          points: [
            '原生兼容 OpenAI /embeddings、/chat/completions 与 Cohere /rerank',
            '连续 3 次 worker 异常自动触发健康熔断，排空释放显卡',
            '单文件零依赖 Python / TypeScript SDK，严禁 3xx 重定向防密钥泄露',
          ],
          img: '/screenshots/zh/04-endpoints-active-code.png',
          imgAlt: 'GPU.Boats Scale-to-Zero 按需模型端点在线试跑与 SDK 代码实拍',
          linkText: '查看按需端点指南',
          linkHref: '/zh/docs/model-endpoints/',
        },
        {
          id: 'mcp-security',
          title: '原生 FastMCP 4 与纵深自托管安全体系',
          body: '通过无状态 stdio FastMCP 4 将最小权限 GPU 工具安全开放给 Antigravity、Claude Code、Codex 与 OpenCode，绝不暴露云平台原始凭据。控制台内建 Argon2id 密码认证、零三方 ALTCHA PoW、2 级团队 RBAC、Webhook SSRF 钉扎与 Caddy 抗量子 TLS 1.3。',
          points: [
            '最小权限 Scoped API Key + 无状态 FastMCP 4 转发进程',
            '纯自托管本地 Web Worker ALTCHA 人机验证，零外部云依赖',
            'Caddy TLS 1.3 优先协商 X25519MLKEM768 后量子混合密钥交换',
          ],
          img: '/screenshots/zh/05-mcp-and-keys.png',
          imgAlt: 'GPU.Boats FastMCP 4 接入与 Scoped API Key 管理界面实拍',
          linkText: '查看安全架构文档',
          linkHref: '/zh/docs/security-architecture/',
        },
      ],
    },
    sdkSection: {
      title: '几分钟接入你的业务站群或 AI Agent',
      subtitle:
        '开箱即用的单文件零依赖客户端，自动处理冷启动 503 重试、强制总截止时间、限制最大响应体体积并阻断重定向泄露 Bearer Key。',
      docsLink: '阅读完整 API & SDK 速查',
    },
    catalogPreview: {
      title: '内置 66 款精选开源模型，开箱即跑',
      subtitle:
        '覆盖 8 大高频场景，从 T4 极速多模态向量检索、实时全双工多模态交互，到基于 Strata / Magnitude 的 35B MoE 分层推理。',
      viewAll: '查看全部 66 款模型目录与体检器',
    },
    deployCta: {
      title: '2 GB 轻量主机即可生产部署，或 5 分钟本机零容器体验',
      subtitle:
        '单写 SQLite WAL 架构无需外接数据库或消息队列，全站状态与加密 Vault 集中在单个 /data 目录，备份与迁移一目了然。',
      dockerTitle: '生产部署：Docker Compose + Caddy PQC',
      dockerDesc: '自动签发 Let’s Encrypt TLS 1.3（X25519MLKEM768），非 root 用户运行，/dev/shm 内存盘隔离凭据。',
      localTitle: '本机体验：Zero-Docker uv 单命令启动',
      localDesc: '一条命令拉起控制平面与控制台；附加 --provider-mode mock 即可 0 费用体验全部交互流程。',
      readInstall: '查看完整安装部署手册',
      starGithub: '前往 GitHub 仓库',
    },
    footer: {
      colProduct: '产品能力',
      colDocs: '用户手册',
      colResources: '开源生态',
      license: '基于 MIT 协议开源。献给掌握自有算力的每一位开发者。',
    },
    docsUi: {
      onThisPage: '本页目录',
      previous: '上一篇',
      next: '下一篇',
      editOnGithub: '在 GitHub 查看源码',
      tocEmpty: '章节概览',
      menuToggle: '文档目录',
      copyCode: '复制',
      copiedCode: '已复制',
    },
  },
} as const;

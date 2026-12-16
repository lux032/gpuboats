import type { IconName } from '../components/Icon.astro';
import { DOC_GROUPS, DOC_NAV_ITEMS, docUrl } from './docsNav';
import { localizePath, type Lang } from './i18n';

export type MegaMenuKey = 'product' | 'models' | 'docs';

export interface ProductMenuItem {
  id: string;
  title: string;
  desc: string;
  spec: string;
  href: string;
  icon: IconName;
}

export interface ModelCategoryShortcut {
  id: string;
  label: string;
  count: number;
  href: string;
}

export interface FeaturedModelItem {
  id: string;
  name: string;
  gpu: string;
  cu15: string;
  logo: string;
  mono?: boolean;
  blueLift?: boolean;
  href: string;
}

export interface MegaMenuPayload {
  triggers: { key: MegaMenuKey; label: string; href: string }[];
  product: {
    items: ProductMenuItem[];
  };
  models: {
    subtitle: string;
    allHref: string;
    allLabel: string;
    calcHref: string;
    calcLabel: string;
    categories: ModelCategoryShortcut[];
    featured: FeaturedModelItem[];
  };
  docs: {
    groups: {
      id: string;
      label: string;
      items: { chapter: string; title: string; href: string }[];
    }[];
  };
}

export function getMegaMenuData(lang: Lang): MegaMenuPayload {
  const zh = lang === 'zh';
  const home = localizePath(lang, '/');
  const modelsUrl = localizePath(lang, '/models/');

  return {
    triggers: [
      { key: 'product', label: zh ? '产品' : 'Product', href: `${home}#features` },
      { key: 'models', label: zh ? '模型库' : 'Models', href: modelsUrl },
      { key: 'docs', label: zh ? '文档' : 'Docs', href: docUrl(lang, 'index') },
    ],
    product: {
      items: [
        {
          id: 'quickstart',
          title: zh ? '3 步快速开始' : '3-Step Quick Start',
          desc: zh ? '从 66 款开源模型或 15 个模板启动任务，跑完自动释放回 0 CU。' : 'Launch 66 curated models or 15 templates with guaranteed release back to 0 CU.',
          spec: '66 Models · 3 Steps',
          href: docUrl(lang, 'quick-start'),
          icon: 'zap',
        },
        {
          id: 'endpoints',
          title: zh ? 'Scale-to-Zero 按需端点' : 'Scale-to-Zero Endpoints',
          desc: zh ? '标准 OpenAI / Cohere API，闲置 0 CU 休眠、流量到达自动唤醒。' : 'OpenAI & Cohere APIs that sleep at 0 CU when idle and wake automatically on traffic.',
          spec: '0.00 CU Idle',
          href: docUrl(lang, 'model-endpoints'),
          icon: 'sliders',
        },
        {
          id: 'preflight',
          title: zh ? '显存与 15 分钟 CU 体检' : 'VRAM & CU Preflight',
          desc: zh ? '实时核算权重、KV Cache、分层 MoE 与 T4 FP8/BF16 硬件架构拦截。' : 'Live weights, KV cache, tiered MoE offload, and T4 FP8 Tensor Core guards.',
          spec: 'T4 FP8 Guard',
          href: `${modelsUrl}#calculator`,
          icon: 'cpu',
        },
        {
          id: 'platforms',
          title: zh ? '7 大算力平台统一纳管' : '7 Unified Compute Clouds',
          desc: zh ? 'Google Colab、优云智算、AutoDL、Modal、RunPod、Kaggle 与 SSH。' : 'Google Colab, CompShare, AutoDL, Modal, RunPod, Kaggle, and self-hosted SSH.',
          spec: '7 Backends',
          href: `${home}#platforms`,
          icon: 'globe',
        },
        {
          id: 'mcp',
          title: zh ? 'FastMCP 4 与多语言 SDK' : 'FastMCP 4 & Drop-in SDKs',
          desc: zh ? '为 Antigravity / Claude Code / Codex 提供受限工具集与零依赖客户端。' : 'Scoped stdio MCP tools for coding agents plus zero-dep Python & TypeScript SDKs.',
          spec: 'FastMCP 4 · SDKs',
          href: docUrl(lang, 'integrations-mcp'),
          icon: 'terminal',
        },
        {
          id: 'security',
          title: zh ? '零信任安全与团队 RBAC' : 'Zero-Trust Security & RBAC',
          desc: zh ? 'AES-256-GCM 凭证库、/dev/shm 内存解封、ALTCHA PoW 与 TLS 1.3 PQC。' : 'AES-256-GCM vault, /dev/shm tmpfs secrets, self-hosted ALTCHA, and Caddy PQC.',
          spec: 'AES-256-GCM · PQC',
          href: docUrl(lang, 'security-architecture'),
          icon: 'shield',
        },
      ],
    },
    models: {
      subtitle: zh
        ? '每款模型均附真实参数量、推荐精度、T4/L4/A100 显存体检与 15 分钟 CU 参考。'
        : 'Every model ships with verified parameter geometry, quantization defaults, and 15-minute CU estimates.',
      allHref: modelsUrl,
      allLabel: zh ? '浏览全部 66 款模型' : 'Browse all 66 models',
      calcHref: `${modelsUrl}#calculator`,
      calcLabel: zh ? '打开在线显存体检器' : 'Open VRAM Preflight Calculator',
      categories: [
        { id: 'llm', label: zh ? '通用 LLM 与 Agent' : 'LLM & Agents', count: 23, href: `${modelsUrl}#catalog` },
        { id: 'embedding', label: zh ? '语义向量与精排' : 'Embedding & Rerank', count: 7, href: `${modelsUrl}#catalog` },
        { id: 'translation', label: zh ? '专业多语言翻译' : 'Translation', count: 2, href: `${modelsUrl}#catalog` },
        { id: 'ocr', label: zh ? '文档 OCR 与视觉理解' : 'OCR & Vision', count: 6, href: `${modelsUrl}#catalog` },
        { id: 'realtime_omni', label: zh ? '实时多模态交互' : 'Realtime Omni', count: 6, href: `${modelsUrl}#catalog` },
        { id: 'image', label: zh ? '设计与图像生成' : 'Image & Design', count: 14, href: `${modelsUrl}#catalog` },
        { id: 'audio', label: zh ? '语音合成与音视频' : 'Speech, TTS & Video', count: 8, href: `${modelsUrl}#catalog` },
      ],
      featured: [
        {
          id: 'google/embeddinggemma-2',
          name: 'EmbeddingGemma 2',
          gpu: 'T4',
          cu15: '~0.5 CU/15m',
          logo: '/logos/gemma-color.svg',
          href: `${modelsUrl}#calculator`,
        },
        {
          id: 'Qwen/Qwen3.8-27B',
          name: 'Qwen3.8-27B',
          gpu: 'L4',
          cu15: '~1.2 CU/15m',
          logo: '/logos/qwen-color.svg',
          blueLift: true,
          href: `${modelsUrl}#calculator`,
        },
        {
          id: 'tencent/Hy-MT3-7B',
          name: 'Hy-MT3-7B',
          gpu: 'T4',
          cu15: '~0.5 CU/15m',
          logo: '/logos/hunyuan-color.svg',
          href: `${modelsUrl}#calculator`,
        },
        {
          id: 'jinaai/jina-reranker-v3.5',
          name: 'Jina Reranker v3.5',
          gpu: 'T4',
          cu15: '~0.5 CU/15m',
          logo: '/logos/jina-color.svg',
          href: `${modelsUrl}#calculator`,
        },
      ],
    },
    docs: {
      groups: DOC_GROUPS.map((g) => ({
        id: g.id,
        label: zh ? g.labelZh : g.labelEn,
        items: DOC_NAV_ITEMS.filter((d) => d.group === g.id).map((d) => ({
          chapter: d.chapter,
          title: zh ? d.titleZh : d.titleEn,
          href: docUrl(lang, d.slug),
        })),
      })),
    },
  };
}

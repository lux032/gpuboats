import {
  ArrowLeft,
  ArrowRight,
  CaretDown,
  Check,
  CheckCircle,
  Code,
  Copy,
  Lightning,
  MagnifyingGlass,
  MoonStars,
  PencilSimple,
  Play,
  Plus,
  TerminalWindow,
  Trash,
  WarningCircle,
  X,
} from '@phosphor-icons/react';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  type AcceleratorTierSpec,
  ApiError,
  type AccountRecord,
  type ApiClient,
  type EndpointCapabilityKind,
  type EndpointEngineKind,
  type EndpointLifecycleMode,
  type EndpointPreflightResponse,
  type KvCacheType,
  type LlamaCppEngineConfig,
  type ModelEndpointRecord,
  type T4RecommendationProfile,
  ProviderInfo,
} from '../lib/api';
import {
  formatEstDailyCu,
  formatHoursForCu,
  getEstimatedDailyCu,
  providerSupportsEndpoints,
} from '../lib/billing';
import {
  formatEndpointPauseReason,
  formatEndpointState,
  formatEngineLabel,
  formatT4StrategyTier,
  formatVerificationStatus,
  type Locale,
} from '../lib/i18n';
import { ModelBrandLogo, resolveLogoKeyForModelId } from './ModelBrandLogo';
import { formatEst15MinCu, type EndpointPrefill } from './QuickStartView';
import {
  Pagination,
  TABLE_PAGE_SIZES,
  useClientPagination,
} from './ui/Pagination';
import { Badge, Button, Card, EmptyState, ErrorNotice } from './ui/primitives';

type CapabilityKind = EndpointCapabilityKind;
type EngineKind = EndpointEngineKind;
type PopoverKind = 'protocol' | 'mode' | 'idle' | 'cu' | null;
type CodeLang = 'plugin' | 'python' | 'curl' | 'ts';
type PageTab = 'create' | 'list';

const MODAL_MODEL_PAGE_SIZES = [8, 12] as const;

interface EndpointPresetItem {
  id: string;
  name: string;
  shortName: string;
  vendor: string;
  capability: CapabilityKind;
  engine: EngineKind;
  model_name: string;
  quantization: string;
  accelerator: 'T4' | 'L4' | 'A100' | 'G4';
  t4Fit: boolean;
  paramsLabel: string;
  max_model_len: number | null;
  idle_ttl_seconds: number;
  max_daily_cu: number;
  descZh: string;
  descEn: string;
}

const ALL_ENDPOINT_PRESETS: EndpointPresetItem[] = [
  {
    id: 'ep-hy-mt3-1-8b',
    name: 'Hy-MT3-1.8B (T4)',
    shortName: 'Hy-MT3-1.8B',
    vendor: 'Tencent Hunyuan',
    capability: 'llm',
    engine: 'auto',
    model_name: 'tencent/Hy-MT3-1.8B',
    quantization: 'fp16',
    accelerator: 'T4',
    t4Fit: true,
    paramsLabel: '1.79B · FP16 ~3.6GB',
    max_model_len: 4096,
    idle_ttl_seconds: 300,
    max_daily_cu: 50.0,
    descZh: '专用轻量多语种翻译模型，原生无思考干扰，T4 极速低显存，非常适合常驻翻译 API。',
    descEn: 'Dedicated 1.79B multilingual translator; ~3.6 GB FP16 on T4, ideal for always-on translation APIs.',
  },
  {
    id: 'ep-qwen25-7b-awq',
    name: 'Qwen2.5-7B-Instruct-AWQ (T4)',
    shortName: 'Qwen2.5-7B-AWQ',
    vendor: 'Alibaba Qwen',
    capability: 'llm',
    engine: 'auto',
    model_name: 'Qwen/Qwen2.5-7B-Instruct-AWQ',
    quantization: 'auto',
    accelerator: 'T4',
    t4Fit: true,
    paramsLabel: '7.62B · 真 AWQ ~5.6GB',
    max_model_len: 4096,
    idle_ttl_seconds: 300,
    max_daily_cu: 50.0,
    descZh: '官方预量化 AWQ 4-bit（非假量化），无 <think> 污染，高质量中英/多语种翻译与对话主力。',
    descEn: 'Official pre-quantized 7.6B AWQ (~5.6 GB); non-thinking, high-quality translation & chat on T4.',
  },
  {
    id: 'ep-qwen25-3b',
    name: 'Qwen2.5-3B-Instruct (T4)',
    shortName: 'Qwen2.5-3B',
    vendor: 'Alibaba Qwen',
    capability: 'llm',
    engine: 'auto',
    model_name: 'Qwen/Qwen2.5-3B-Instruct',
    quantization: 'fp16',
    accelerator: 'T4',
    t4Fit: true,
    paramsLabel: '3.09B · FP16 ~6.2GB',
    max_model_len: 8192,
    idle_ttl_seconds: 300,
    max_daily_cu: 50.0,
    descZh: '零量化风险 FP16 轻量指令模型，支持 8K 上下文，冷启动快、兼容性极稳。',
    descEn: 'Zero-quant-risk 3.09B FP16 instruct model with 8K context headroom and fast T4 cold start.',
  },
  {
    id: 'ep-qwen3-4b',
    name: 'Qwen3-4B-Instruct-2507 (T4)',
    shortName: 'Qwen3-4B-2507',
    vendor: 'Alibaba Qwen',
    capability: 'llm',
    engine: 'auto',
    model_name: 'Qwen/Qwen3-4B-Instruct-2507',
    quantization: 'fp16',
    accelerator: 'T4',
    t4Fit: true,
    paramsLabel: '4.02B · FP16 ~8.0GB',
    max_model_len: 4096,
    idle_ttl_seconds: 300,
    max_daily_cu: 50.0,
    descZh: '新一代非思考版 Qwen3 4B 指令模型，原生无需 trust_remote_code，T4 稳定运行。',
    descEn: 'Non-thinking Qwen3 4B instruct checkpoint (auto_map=false); clean FP16 output on T4.',
  },
  {
    id: 'ep-bge-m3',
    name: 'BGE-M3 (T4)',
    shortName: 'BGE-M3',
    vendor: 'BAAI',
    capability: 'embedding',
    engine: 'auto',
    model_name: 'BAAI/bge-m3',
    quantization: 'fp16',
    accelerator: 'T4',
    t4Fit: true,
    paramsLabel: '0.57B · FP16 ~1.2GB',
    max_model_len: null,
    idle_ttl_seconds: 300,
    max_daily_cu: 4.0,
    descZh: 'MIT 商用无忧百语种检索向量基线，T4 FP16 极速启动与稳定推理。',
    descEn: 'MIT 100+ language retrieval embedding baseline; fast & rock-solid FP16 on T4.',
  },
  {
    id: 'ep-qwen3-embed-06b',
    name: 'Qwen3-Embedding-0.6B (T4)',
    shortName: 'Qwen3-Embed-0.6B',
    vendor: 'Alibaba Qwen',
    capability: 'embedding',
    engine: 'auto',
    model_name: 'Qwen/Qwen3-Embedding-0.6B',
    quantization: 'fp16',
    accelerator: 'T4',
    t4Fit: true,
    paramsLabel: '0.60B · FP16 ~1.2GB',
    max_model_len: null,
    idle_ttl_seconds: 300,
    max_daily_cu: 4.0,
    descZh: 'Apache 2.0 现代轻量向量模型，32K 上下文支持，仅占 ~1.2GB T4 显存。',
    descEn: 'Apache 2.0 modern 0.6B embedding with 32K context support and tiny ~1.2 GB T4 footprint.',
  },
  {
    id: 'ep-bge-rerank-v2',
    name: 'BGE Reranker v2 M3 (T4)',
    shortName: 'BGE Reranker v2',
    vendor: 'BAAI',
    capability: 'rerank',
    engine: 'auto',
    model_name: 'BAAI/bge-reranker-v2-m3',
    quantization: 'fp16',
    accelerator: 'T4',
    t4Fit: true,
    paramsLabel: '0.57B · FP16 ~1.2GB',
    max_model_len: null,
    idle_ttl_seconds: 300,
    max_daily_cu: 4.0,
    descZh: 'Apache 2.0 多语言 Cross-Encoder 搜索精排基线，T4 开箱即用。',
    descEn: 'Apache 2.0 multilingual CrossEncoder reranker; works out-of-the-box on T4.',
  },
];

const QUICK_SCENARIO_CHIPS: ReadonlyArray<{
  slug: string;
  tagZh: string;
  tagEn: string;
  label: string;
}> = [
  { slug: 'ep-hy-mt3-1-8b', tagZh: '极速翻译', tagEn: 'Fast Translate', label: 'Hy-MT3-1.8B' },
  { slug: 'ep-qwen25-7b-awq', tagZh: '高质翻译/对话', tagEn: 'Quality AWQ', label: 'Qwen2.5-7B-AWQ' },
  { slug: 'ep-bge-m3', tagZh: '语义检索', tagEn: 'Embeddings', label: 'BGE-M3' },
  { slug: 'ep-bge-rerank-v2', tagZh: '搜索精排', tagEn: 'Rerank', label: 'BGE Reranker v2' },
];

const PROTOCOL_OPTIONS: ReadonlyArray<{
  id: CapabilityKind;
  zh: string;
  en: string;
  pathSuffix: string;
  hintZh: string;
  hintEn: string;
}> = [
  {
    id: 'embedding',
    zh: '语义向量 API',
    en: 'Embeddings API',
    pathSuffix: 'embeddings',
    hintZh: 'OpenAI /embeddings 兼容 · 文本检索与知识库向量化',
    hintEn: 'OpenAI /embeddings compatible · semantic search & RAG',
  },
  {
    id: 'rerank',
    zh: '搜索精排 API',
    en: 'Rerank API',
    pathSuffix: 'rerank',
    hintZh: 'Cohere / Jina /rerank 兼容 · 搜索结果相关度重排',
    hintEn: 'Cohere / Jina /rerank compatible · relevance reranking',
  },
  {
    id: 'llm',
    zh: '对话与翻译 API',
    en: 'Chat & Translate API',
    pathSuffix: 'chat/completions',
    hintZh: 'OpenAI /chat/completions 兼容 · 问答、翻译与工具调用',
    hintEn: 'OpenAI /chat/completions compatible · chat, translate, tools',
  },
  {
    id: 'image',
    zh: '开源生图画室 API',
    en: 'Image Studio API',
    pathSuffix: 'images/generations',
    hintZh: 'OpenAI /images/generations & /edits 兼容 · 无头 ComfyUI 一卡多模型热切',
    hintEn: 'OpenAI /images/generations & /edits · headless ComfyUI multi-model slot',
  },
];

const IDLE_TTL_OPTIONS: ReadonlyArray<{
  seconds: number;
  zh: string;
  en: string;
  hintZh: string;
  hintEn: string;
}> = [
  { seconds: 180, zh: '3 分钟', en: '3 min', hintZh: '极速回收 · 最省 CU', hintEn: 'Fastest sleep · lowest CU' },
  { seconds: 300, zh: '5 分钟', en: '5 min', hintZh: '推荐均衡 · 兼顾连调', hintEn: 'Balanced default' },
  { seconds: 900, zh: '15 分钟', en: '15 min', hintZh: '减少高频冷启动', hintEn: 'Fewer cold starts' },
  { seconds: 1800, zh: '30 分钟', en: '30 min', hintZh: '适合间歇工作流', hintEn: 'Intermittent sessions' },
  { seconds: 3600, zh: '60 分钟', en: '60 min', hintZh: '长尾等待窗口', hintEn: 'Extended warm window' },
  { seconds: 7200, zh: '120 分钟', en: '120 min', hintZh: '按需模式最长闲置', hintEn: 'Max scale-to-zero TTL' },
];

const DAILY_CU_OPTIONS: ReadonlyArray<{
  value: number;
  zh: string;
  en: string;
  hintZh: string;
  hintEn: string;
}> = [
  { value: 4, zh: '4 CU', en: '4 CU', hintZh: '按需轻量检索（T4 约 2h）', hintEn: 'Light on-demand (~2h T4)' },
  { value: 15, zh: '15 CU', en: '15 CU', hintZh: '按需高频 / 日间工作（T4 约 7.5h）', hintEn: 'Workday burst (~7.5h T4)' },
  { value: 24, zh: '24 CU', en: '24 CU', hintZh: '半天常驻（T4 约 12h）', hintEn: 'Half-day always-on (~12h T4)' },
  { value: 50, zh: '50 CU', en: '50 CU', hintZh: 'T4 全天 24h 常驻推荐', hintEn: 'Full 24h T4 always-on' },
  { value: 120, zh: '120 CU', en: '120 CU', hintZh: 'L4 全天 24h 常驻推荐', hintEn: 'Full 24h L4 always-on' },
];

function sanitizeSlug(raw: string): string {
  const cleaned = raw
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9-]+/g, '-')
    .replace(/^-+|-+$/g, '');
  return cleaned.slice(0, 48);
}

function makeUniqueSlug(baseSlug: string, existing: ModelEndpointRecord[]): string {
  const base = sanitizeSlug(baseSlug) || 'ep-model';
  const taken = new Set(existing.map((e) => e.id));
  if (!taken.has(base)) return base;
  for (let i = 2; i < 100; i += 1) {
    const candidate = `${base}-${i}`.slice(0, 48);
    if (!taken.has(candidate)) return candidate;
  }
  return `${base}-${Date.now().toString().slice(-4)}`.slice(0, 48);
}

function protocolPath(cap: CapabilityKind): string {
  if (cap === 'embedding') return 'embeddings';
  if (cap === 'rerank') return 'rerank';
  if (cap === 'image') return 'images/generations';
  return 'chat/completions';
}

function protocolLabel(cap: CapabilityKind, locale: Locale): string {
  const hit = PROTOCOL_OPTIONS.find((p) => p.id === cap);
  if (!hit) return cap;
  return locale === 'zh' ? hit.zh : hit.en;
}

function formatIdleLabel(seconds: number, locale: Locale): string {
  const mins = Math.max(1, Math.round(seconds / 60));
  return locale === 'zh' ? `${mins} 分钟` : `${mins} min`;
}

function estWakeSeconds(accelerator: string, engine: EngineKind): number {
  if (engine === 'llamacpp') return 40;
  if (engine === 'strata' || engine === 'magnitude') return 55;
  if (accelerator === 'A100' || accelerator === 'G4' || accelerator === 'H100') return 45;
  if (accelerator === 'L4') return 35;
  if (accelerator === 'CPU') return 15;
  return 25;
}

function verificationTone(status: string | null | undefined) {
  if (status === 'verified') return 'ok' as const;
  if (status === 'theoretical') return 'brand' as const;
  if (status === 'risky') return 'warn' as const;
  if (status === 'incompatible') return 'danger' as const;
  return 'neutral' as const;
}

function parseKvCacheType(val: unknown): KvCacheType | null {
  if (val === 'f16' || val === 'q8_0' || val === 'q4_0') return val;
  return null;
}

function formatShortFileName(path: string | null | undefined): string {
  if (!path) return '';
  const parts = path.split('/');
  return parts[parts.length - 1] || path;
}

function endpointTone(state: string) {
  if (state === 'warm') return 'ok' as const;
  if (state === 'hunting' || state === 'warming' || state === 'draining' || state === 'stopping') {
    return 'warn' as const;
  }
  if (state === 'error') return 'danger' as const;
  return 'neutral' as const;
}

function buildIntegrationCode(
  ep: {
    id: string;
    capability: CapabilityKind;
    model_name: string;
    accelerator: string;
    idle_ttl_seconds: number;
    lifecycle_mode?: EndpointLifecycleMode;
  },
  lang: CodeLang,
  origin: string,
  locale: Locale
): string {
  const baseUrl = `${origin}/api/v1/endpoints/${ep.id}`;
  const fullUrl = `${baseUrl}/${protocolPath(ep.capability)}`;
  const idleMin = Math.max(1, Math.round(ep.idle_ttl_seconds / 60));
  const isAlwaysOn = ep.lifecycle_mode === 'always_on';
  const modeHintZh = isAlwaysOn
    ? `Colab 常驻模式 (${ep.accelerator}) · 定时保活 + 掉线自愈`
    : `空闲 ${idleMin} 分钟自动休眠回 0 CU (${ep.accelerator})`;
  const modeHintEn = isAlwaysOn
    ? `Colab Always-On (${ep.accelerator}) · periodic keep-alive + self-heal`
    : `Auto-sleeps to 0 CU after ${idleMin}m idle (${ep.accelerator})`;

  if (lang === 'plugin' && ep.capability === 'llm') {
    return locale === 'zh'
      ? `# 沉浸式翻译 / Bob / Pot / OpenAI 兼容客户端配置
# 模式：${modeHintZh}

OpenAI Base URL (API 地址):
  ${baseUrl}

API Key (建议签发仅含 endpoints:invoke 作用域密钥):
  gb_live_YOUR_SCOPED_KEY

Model (模型名):
  ${ep.model_name}

已内置兼容能力:
  ✓ GET  ${baseUrl}/models            (测试连接 / 模型发现)
  ✓ POST ${baseUrl}/chat/completions  (支持 stream: true SSE 与 CORS 跨域)
  ✓ 提示：翻译模型若为 Qwen3 思考版，可在自定义参数中附带 "enable_thinking": false`
      : `# Immersive Translate / Bob / Pot / OpenAI-Compatible Clients
# Mode: ${modeHintEn}

OpenAI Base URL:
  ${baseUrl}

API Key (use a scoped endpoints:invoke key):
  gb_live_YOUR_SCOPED_KEY

Model ID:
  ${ep.model_name}

Built-in Compatibility:
  ✓ GET  ${baseUrl}/models            (connection test / model discovery)
  ✓ POST ${baseUrl}/chat/completions  (stream: true SSE + Bearer CORS)
  ✓ Tip: pass "enable_thinking": false for Qwen3 thinking checkpoints`;
  }

  if (ep.capability === 'embedding') {
    if (lang === 'python') {
      return `from openai import OpenAI

# ${locale === 'zh' ? modeHintZh : modeHintEn}
client = OpenAI(
  base_url="${baseUrl}",
  api_key="gb_live_YOUR_SCOPED_KEY",
)

res = client.embeddings.create(
  model="${ep.model_name}",
  input=["Linux kernel epoll event loop optimization"],
)
print(len(res.data[0].embedding))`;
    }
    if (lang === 'curl') {
      return `curl -X POST "${fullUrl}" \\
  -H "Authorization: Bearer gb_live_YOUR_SCOPED_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{
    "input": ["Linux kernel epoll event loop optimization"],
    "normalize": true,
    "wait": true
  }'`;
    }
    return `import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "${baseUrl}",
  apiKey: process.env.GPU_BOATS_API_KEY,
});

const res = await client.embeddings.create({
  model: "${ep.model_name}",
  input: ["Linux kernel epoll event loop optimization"],
});
console.log(res.data[0].embedding.slice(0, 6));`;
  }

  if (ep.capability === 'rerank') {
    if (lang === 'python') {
      return `import httpx

# ${locale === 'zh' ? `Cohere /rerank 兼容 · ${modeHintZh}` : `Cohere /rerank compatible · ${modeHintEn}`}
resp = httpx.post(
    "${fullUrl}",
    headers={"Authorization": "Bearer gb_live_YOUR_SCOPED_KEY"},
    json={
        "query": "Linux epoll tuning",
        "documents": ["Pasta recipe", "Linux epoll guide", "Nginx workers"],
        "return_documents": True,
        "wait": True,
    },
    timeout=120,
)
print(resp.json()["results"])`;
    }
    if (lang === 'curl') {
      return `curl -X POST "${fullUrl}" \\
  -H "Authorization: Bearer gb_live_YOUR_SCOPED_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{
    "query": "Linux epoll tuning",
    "documents": ["Pasta recipe", "Linux epoll guide", "Nginx workers"],
    "return_documents": true,
    "wait": true
  }'`;
    }
    return `const res = await fetch("${fullUrl}", {
  method: "POST",
  headers: {
    Authorization: \`Bearer \${process.env.GPU_BOATS_API_KEY}\`,
    "Content-Type": "application/json",
  },
  body: JSON.stringify({
    query: "Linux epoll tuning",
    documents: ["Pasta recipe", "Linux epoll guide", "Nginx workers"],
    return_documents: true,
    wait: true,
  }),
});
console.log(await res.json());`;
  }

  if (lang === 'python') {
    return `from openai import OpenAI

# ${locale === 'zh' ? `OpenAI Chat 兼容 · ${modeHintZh}` : `OpenAI Chat compatible · ${modeHintEn}`}
client = OpenAI(
  base_url="${baseUrl}",
  api_key="gb_live_YOUR_SCOPED_KEY",
)

res = client.chat.completions.create(
  model="${ep.model_name}",
  messages=[
    {"role": "system", "content": "You are a precise technical translator."},
    {"role": "user", "content": "Translate to Chinese: Always-on GPU endpoints eliminate cold starts."},
  ],
  max_tokens=256,
  stream=False,
)
print(res.choices[0].message.content)`;
  }
  if (lang === 'curl') {
    return `curl -X POST "${fullUrl}" \\
  -H "Authorization: Bearer gb_live_YOUR_SCOPED_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "${ep.model_name}",
    "messages": [{"role": "user", "content": "Translate to Chinese: Hello world"}],
    "max_tokens": 256,
    "stream": true
  }'`;
  }
  return `import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "${baseUrl}",
  apiKey: process.env.GPU_BOATS_API_KEY,
});

const res = await client.chat.completions.create({
  model: "${ep.model_name}",
  messages: [{ role: "user", content: "Translate to Chinese: Hello world" }],
  max_tokens: 256,
});
console.log(res.choices[0].message.content);`;
}

interface EndpointsViewProps {
  client: ApiClient;
  locale: Locale;
  hasAdminScope: boolean;
  accounts: AccountRecord[];
  providers: ProviderInfo[];
  endpoints: ModelEndpointRecord[];
  prefill?: EndpointPrefill | null;
  onConsumePrefill?: () => void;
  isLoading: boolean;
  onNotify: (tone: 'ok' | 'danger', msg: string) => void;
  onRefresh: () => Promise<void>;
}

export const EndpointsView: React.FC<EndpointsViewProps> = ({
  client,
  locale,
  hasAdminScope,
  accounts,
  providers,
  endpoints,
  prefill,
  onConsumePrefill,
  isLoading,
  onNotify,
  onRefresh,
}) => {
  // Primary navigation: default always 'create' (Sentence Builder) per user choice 1A
  const [activeTab, setActiveTab] = useState<PageTab>('create');
  // Inside 'create' tab: null = Step 1 Sentence Builder; endpointId = Step 2 In-Place Live Test & Code
  const [playgroundEpId, setPlaygroundEpId] = useState<string | null>(null);
  const [lastCreatedEp, setLastCreatedEp] = useState<ModelEndpointRecord | null>(null);

  // Sentence Builder form state (defaults to verified T4 translator)
  const [epId, setEpId] = useState('ep-hy-mt3-1-8b');
  const [epName, setEpName] = useState('Hy-MT3-1.8B (T4)');
  const [capability, setCapability] = useState<CapabilityKind>('llm');
  const [engine, setEngine] = useState<EngineKind>('auto');
  const [accountId, setAccountId] = useState(accounts[0]?.id ?? '');
  const [modelName, setModelName] = useState('tencent/Hy-MT3-1.8B');
  const [quantization, setQuantization] = useState('fp16');
  const [accelerator, setAccelerator] = useState('T4');
  const [fallbackTiers, setFallbackTiers] = useState<AcceleratorTierSpec[]>([]);
  const [huntEnabled, setHuntEnabled] = useState(false);
  const [huntMaxSeconds, setHuntMaxSeconds] = useState(1800);
  const [lifecycleMode, setLifecycleMode] = useState<EndpointLifecycleMode>('scale_to_zero');
  const [idleTtl, setIdleTtl] = useState(300);
  const [maxDailyCu, setMaxDailyCu] = useState(4.0);
  const [maxModelLen, setMaxModelLen] = useState<number | null>(4096);
  const [modelFile, setModelFile] = useState<string | null>(null);
  const [modelRevision, setModelRevision] = useState('');
  const [nGpuLayers, setNGpuLayers] = useState(-1);
  const [parallelSlots, setParallelSlots] = useState(2);
  const [batchSize, setBatchSize] = useState(512);
  const [ubatchSize, setUbatchSize] = useState(256);
  const [kvCacheType, setKvCacheType] = useState<KvCacheType>('f16');
  const [flashAttn, setFlashAttn] = useState(true);
  const [allowRiskyDeploy, setAllowRiskyDeploy] = useState(false);
  const [activeT4Tier, setActiveT4Tier] = useState<string | null>(null);
  const userPickedQuantRef = useRef(false);
  const userPickedMaxLenRef = useRef(false);
  const userPickedFileRef = useRef(false);
  const llamaParamsTouchedRef = useRef(false);

  // Live pre-flight check state
  const [preflight, setPreflight] = useState<EndpointPreflightResponse | null>(null);
  const [preflightLoading, setPreflightLoading] = useState(false);
  const [preflightErr, setPreflightErr] = useState<string | null>(null);
  const preflightSeqRef = useRef(0);

  // Edit endpoint modal state (PATCH /api/v1/endpoints/{id})
  const [editingEp, setEditingEp] = useState<ModelEndpointRecord | null>(null);
  const [editMode, setEditMode] = useState<EndpointLifecycleMode>('scale_to_zero');
  const [editIdleTtl, setEditIdleTtl] = useState(300);
  const [editMaxDailyCu, setEditMaxDailyCu] = useState(50.0);
  const [editEngine, setEditEngine] = useState<EngineKind>('auto');
  const [editModelName, setEditModelName] = useState('');
  const [editModelFile, setEditModelFile] = useState('');
  const [editModelRevision, setEditModelRevision] = useState('');
  const [editQuantization, setEditQuantization] = useState('auto');
  const [editAccelerator, setEditAccelerator] = useState('T4');
  const [editFallbackTiers, setEditFallbackTiers] = useState<AcceleratorTierSpec[]>([]);
  const [editHuntEnabled, setEditHuntEnabled] = useState(false);
  const [editHuntMaxSeconds, setEditHuntMaxSeconds] = useState(1800);
  const [editMaxModelLen, setEditMaxModelLen] = useState('');
  const [editNGpuLayers, setEditNGpuLayers] = useState(-1);
  const [editParallelSlots, setEditParallelSlots] = useState(2);
  const [editKvCacheType, setEditKvCacheType] = useState<KvCacheType>('f16');
  const [editFlashAttn, setEditFlashAttn] = useState(true);
  const [editAllowRiskyDeploy, setEditAllowRiskyDeploy] = useState(false);
  const [savingEdit, setSavingEdit] = useState(false);

  // Interactive token popovers, modal & inline slug editing
  const [openPopover, setOpenPopover] = useState<PopoverKind>(null);
  const [modelModalOpen, setModelModalOpen] = useState(false);
  const [editingSlug, setEditingSlug] = useState(false);
  const [slugDraft, setSlugDraft] = useState('ep-hy-mt3-1-8b');
  const [customCuInput, setCustomCuInput] = useState('');
  const [advancedOpen, setAdvancedOpen] = useState(false);

  // Verified preset picker modal filters
  const [presetCapFilter, setPresetCapFilter] = useState<'all' | CapabilityKind>('all');
  const [presetGpuFilter, setPresetGpuFilter] = useState<'all' | 'T4' | 'L4' | 'G4' | 'A100'>('T4');
  const [presetSearch, setPresetSearch] = useState('');

  // Async states (per-endpoint busy map + playground request seq guard, Pi P2-3)
  const [creating, setCreating] = useState(false);
  const [busyIds, setBusyIds] = useState<Record<string, boolean>>({});
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const playgroundSeqRef = useRef(0);

  const isEndpointBusy = (id: string) => Boolean(busyIds[id]);
  const setEndpointBusy = (id: string, busy: boolean) => {
    setBusyIds((prev) => {
      if (busy) return { ...prev, [id]: true };
      const next = { ...prev };
      delete next[id];
      return next;
    });
  };

  // Step 2 Playground & Integration Code states
  const [testInput, setTestInput] = useState('Linux kernel epoll event loop optimization');
  const [testDocs, setTestDocs] = useState(
    'Cooking pasta recipe\nLinux kernel epoll tuning guide\nNginx worker connections'
  );
  const [testing, setTesting] = useState(false);
  const [testOutput, setTestOutput] = useState<string | null>(null);
  const [testError, setTestError] = useState<string | null>(null);
  const [codeLang, setCodeLang] = useState<CodeLang>('python');
  const [copiedTarget, setCopiedTarget] = useState<'baseUrl' | 'model' | 'url' | 'code' | null>(null);

  const sentenceCardRef = useRef<HTMLDivElement | null>(null);
  const slugInputRef = useRef<HTMLInputElement | null>(null);
  const modalSearchRef = useRef<HTMLInputElement | null>(null);
  const editModalPanelRef = useRef<HTMLDivElement | null>(null);
  const editModalReturnFocusRef = useRef<HTMLElement | null>(null);

  const eligibleAccounts = useMemo(
    () => accounts.filter((a) => providerSupportsEndpoints(a.provider, providers)),
    [accounts, providers]
  );

  const activeAcc = useMemo(() => {
    if (accountId && eligibleAccounts.some((a) => a.id === accountId)) {
      return accountId;
    }
    return eligibleAccounts[0]?.id ?? '';
  }, [accountId, eligibleAccounts]);

  const activeAccRecord = useMemo(
    () => eligibleAccounts.find((a) => a.id === activeAcc) ?? null,
    [eligibleAccounts, activeAcc]
  );

  const providerAccelerators = useMemo(() => {
    if (!activeAccRecord) return ['T4', 'L4', 'G4', 'A100', 'H100', 'CPU'];
    const prov = providers.find((p) => p.name === activeAccRecord.provider);
    if (prov?.accelerators?.length) return prov.accelerators;
    return ['T4', 'L4', 'G4', 'A100', 'H100', 'CPU'];
  }, [activeAccRecord, providers]);

  useEffect(() => {
    if (providerAccelerators.length > 0 && !providerAccelerators.includes(accelerator)) {
      setAccelerator(providerAccelerators[0]);
    }
  }, [providerAccelerators, accelerator]);
  const origin =
    typeof window !== 'undefined' && window.location?.origin
      ? window.location.origin
      : 'http://127.0.0.1:8199';

  const matchedPreset = useMemo(
    () => ALL_ENDPOINT_PRESETS.find((p) => p.model_name === modelName) ?? null,
    [modelName]
  );

  const displayModelShort = useMemo(() => {
    if (matchedPreset) return matchedPreset.shortName;
    const tail = modelName.split('/').pop();
    return tail && tail.trim() ? tail.trim() : modelName || 'Custom Model';
  }, [matchedPreset, modelName]);

  const slugAlreadyExists = useMemo(
    () => endpoints.some((e) => e.id === epId.trim()),
    [endpoints, epId]
  );

  const activePlaygroundEp = useMemo<ModelEndpointRecord | null>(() => {
    if (!playgroundEpId) return null;
    const live = endpoints.find((e) => e.id === playgroundEpId);
    if (live) return live;
    if (lastCreatedEp && lastCreatedEp.id === playgroundEpId) return lastCreatedEp;
    return null;
  }, [endpoints, playgroundEpId, lastCreatedEp]);

  const effectiveEngine: string =
    engine === 'auto'
      ? preflight?.resolved_engine ??
        (modelFile?.toLowerCase().endsWith('.gguf')
          ? 'llamacpp'
          : capability === 'llm'
            ? 'vllm'
            : 'sentence-transformers')
      : engine;
  const isLlamaCpp = effectiveEngine === 'llamacpp';
  const selectedModelFile = modelFile ?? preflight?.recommended_model_file ?? null;

  const llamaCppConfig = useMemo<LlamaCppEngineConfig>(
    () => ({
      n_gpu_layers: nGpuLayers,
      parallel_slots: parallelSlots,
      batch_size: batchSize,
      ubatch_size: ubatchSize,
      kv_cache_type: kvCacheType,
      flash_attn: flashAttn,
    }),
    [nGpuLayers, parallelSlots, batchSize, ubatchSize, kvCacheType, flashAttn]
  );

  // Invalidate risk consent whenever any deployment input changes
  useEffect(() => {
    setAllowRiskyDeploy(false);
  }, [
    modelName,
    modelFile,
    modelRevision,
    capability,
    accelerator,
    quantization,
    engine,
    maxModelLen,
    llamaCppConfig,
  ]);

  const resetLlamaFormState = () => {
    setModelFile(null);
    setModelRevision('');
    setNGpuLayers(-1);
    setParallelSlots(2);
    setBatchSize(512);
    setUbatchSize(256);
    setKvCacheType('f16');
    setFlashAttn(true);
    setAllowRiskyDeploy(false);
    setActiveT4Tier(null);
    userPickedFileRef.current = false;
    llamaParamsTouchedRef.current = false;
  };

  // Sync incoming prefill from QuickStart ("部署为按需端点")
  useEffect(() => {
    if (!prefill) return;
    const nextSlug = makeUniqueSlug(prefill.id, endpoints);
    setEpId(nextSlug);
    setSlugDraft(nextSlug);
    setEpName(prefill.name);
    setCapability(prefill.capability);
    setEngine(prefill.engine ?? 'auto');
    setModelName(prefill.model_name);
    setQuantization(prefill.quantization);
    setAccelerator(prefill.accelerator);
    setLifecycleMode('scale_to_zero');
    setIdleTtl(prefill.idle_ttl_seconds);
    setMaxDailyCu(prefill.max_daily_cu);
    setMaxModelLen(null);
    userPickedQuantRef.current = false;
    userPickedMaxLenRef.current = false;
    resetLlamaFormState();
    setActiveTab('create');
    setPlaygroundEpId(null);
    onConsumePrefill?.();
  }, [prefill, onConsumePrefill, endpoints]);

  // Debounced live pre-flight check whenever custom model / capability / GPU / quant / GGUF params change
  useEffect(() => {
    // Always invalidate prior in-flight responses and clear stale recommendations immediately
    const seq = ++preflightSeqRef.current;
    setPreflight(null);
    setPreflightErr(null);

    const trimmed = modelName.trim();
    if (!trimmed || !/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}\/[a-zA-Z0-9._-]{1,128}$/.test(trimmed)) {
      setPreflightLoading(false);
      return;
    }
    setPreflightLoading(true);
    const shouldSendLlamaCfg =
      engine === 'llamacpp' || Boolean(modelFile) || llamaParamsTouchedRef.current;
    const timer = window.setTimeout(() => {
      void client
        .preflightEndpoint({
          model_name: trimmed,
          model_file: modelFile,
          model_revision: modelRevision.trim() || null,
          capability,
          accelerator,
          quantization,
          engine,
          max_model_len: maxModelLen,
          engine_config: shouldSendLlamaCfg
            ? ({ ...llamaCppConfig } as Record<string, unknown>)
            : null,
          fetch_hf: true,
        })
        .then((res) => {
          if (preflightSeqRef.current !== seq) return;
          setPreflight(res);
          setPreflightErr(null);
          // Automatically populate untouched recommendations for custom models
          if (
            res.status !== 'incompatible' &&
            res.resolved_engine !== 'llamacpp' &&
            !userPickedQuantRef.current &&
            res.recommended_quantization &&
            res.recommended_quantization !== quantization &&
            !matchedPreset
          ) {
            setQuantization(res.recommended_quantization);
          }
          if (
            res.status !== 'incompatible' &&
            !userPickedMaxLenRef.current &&
            res.recommended_max_model_len != null &&
            maxModelLen === null
          ) {
            setMaxModelLen(res.recommended_max_model_len);
          }
        })
        .catch((err) => {
          if (preflightSeqRef.current !== seq) return;
          setPreflight(null);
          setPreflightErr(err instanceof Error ? err.message : String(err));
        })
        .finally(() => {
          if (preflightSeqRef.current === seq) {
            setPreflightLoading(false);
          }
        });
    }, 450);
    return () => window.clearTimeout(timer);
  }, [
    client,
    modelName,
    modelFile,
    modelRevision,
    capability,
    accelerator,
    quantization,
    engine,
    maxModelLen,
    llamaCppConfig,
    matchedPreset,
  ]);

  // Focus management & Tab trap for the Edit Endpoint modal
  useEffect(() => {
    if (!editingEp) return;
    const panel = editModalPanelRef.current;
    if (!panel) return;
    const focusables = panel.querySelectorAll<HTMLElement>(
      'button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'
    );
    if (focusables.length > 0) {
      focusables[0].focus();
    }
    const onTrapKeyDown = (e: KeyboardEvent) => {
      if (e.key !== 'Tab' || !editModalPanelRef.current) return;
      const items = editModalPanelRef.current.querySelectorAll<HTMLElement>(
        'button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'
      );
      if (items.length === 0) return;
      const first = items[0];
      const last = items[items.length - 1];
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    };
    window.addEventListener('keydown', onTrapKeyDown);
    return () => {
      window.removeEventListener('keydown', onTrapKeyDown);
      editModalReturnFocusRef.current?.focus();
    };
  }, [editingEp]);

  // Focus slug input when entering inline edit
  useEffect(() => {
    if (editingSlug) {
      slugInputRef.current?.focus();
      slugInputRef.current?.select();
    }
  }, [editingSlug]);

  // Focus modal search input on open
  useEffect(() => {
    if (modelModalOpen) {
      window.setTimeout(() => modalSearchRef.current?.focus(), 40);
    }
  }, [modelModalOpen]);

  // Dismiss popovers & modal on Escape / outside click
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setOpenPopover(null);
        setModelModalOpen(false);
        setEditingEp(null);
        setConfirmDeleteId(null);
        if (editingSlug) {
          setEditingSlug(false);
          setSlugDraft(epId);
        }
      }
    };
    const onMouseDown = (e: MouseEvent) => {
      if (!openPopover) return;
      const target = e.target as HTMLElement | null;
      if (target?.closest('[data-ep-popover-anchor]')) return;
      setOpenPopover(null);
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('mousedown', onMouseDown);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('mousedown', onMouseDown);
    };
  }, [openPopover, editingSlug, epId]);

  const applyPreset = (p: EndpointPresetItem) => {
    const nextSlug = makeUniqueSlug(p.id, endpoints);
    setEpId(nextSlug);
    setSlugDraft(nextSlug);
    setEpName(p.name);
    setCapability(p.capability);
    setEngine(p.engine);
    setModelName(p.model_name);
    setQuantization(p.quantization);
    setAccelerator(p.accelerator);
    setMaxModelLen(p.max_model_len);
    userPickedQuantRef.current = false;
    userPickedMaxLenRef.current = false;
    resetLlamaFormState();
    setIdleTtl(p.idle_ttl_seconds);
    const estDaily = getEstimatedDailyCu(p.accelerator);
    setMaxDailyCu(
      lifecycleMode === 'always_on' && estDaily !== null
        ? Math.max(Math.ceil(estDaily / 5) * 5, p.max_daily_cu)
        : p.max_daily_cu
    );
    setModelModalOpen(false);
    setOpenPopover(null);
  };

  const applyT4Profile = (profile: T4RecommendationProfile) => {
    if (profile.model_file) {
      userPickedFileRef.current = true;
      setModelFile(profile.model_file);
    }
    userPickedMaxLenRef.current = true;
    setMaxModelLen(profile.max_model_len);
    if (profile.engine_config) {
      const cfg = profile.engine_config;
      llamaParamsTouchedRef.current = true;
      if (typeof cfg.n_gpu_layers === 'number') setNGpuLayers(cfg.n_gpu_layers);
      if (typeof cfg.parallel_slots === 'number') setParallelSlots(cfg.parallel_slots);
      if (typeof cfg.batch_size === 'number') setBatchSize(cfg.batch_size);
      if (typeof cfg.ubatch_size === 'number') setUbatchSize(cfg.ubatch_size);
      const kv = parseKvCacheType(cfg.kv_cache_type);
      if (kv) setKvCacheType(kv);
      if (typeof cfg.flash_attn === 'boolean') setFlashAttn(cfg.flash_attn);
    }
    setActiveT4Tier(profile.tier);
    setAllowRiskyDeploy(false);
  };

  const applyPreflightRecommendations = () => {
    if (!preflight) return;
    if (preflight.resolved_engine === 'llamacpp') {
      if (preflight.recommended_model_file) {
        userPickedFileRef.current = true;
        setModelFile(preflight.recommended_model_file);
      }
      if (preflight.recommended_max_model_len != null) {
        userPickedMaxLenRef.current = true;
        setMaxModelLen(preflight.recommended_max_model_len);
      }
      if (preflight.recommended_engine_config) {
        const cfg = preflight.recommended_engine_config;
        llamaParamsTouchedRef.current = true;
        if (typeof cfg.n_gpu_layers === 'number') setNGpuLayers(cfg.n_gpu_layers);
        if (typeof cfg.parallel_slots === 'number') setParallelSlots(cfg.parallel_slots);
        if (typeof cfg.batch_size === 'number') setBatchSize(cfg.batch_size);
        if (typeof cfg.ubatch_size === 'number') setUbatchSize(cfg.ubatch_size);
        const kv = parseKvCacheType(cfg.kv_cache_type);
        if (kv) setKvCacheType(kv);
        if (typeof cfg.flash_attn === 'boolean') setFlashAttn(cfg.flash_attn);
      }
      if (preflight.detected_revision && !modelRevision.trim()) {
        setModelRevision(preflight.detected_revision);
      }
    } else {
      userPickedQuantRef.current = true;
      setQuantization(preflight.recommended_quantization);
      if (preflight.recommended_max_model_len != null) {
        userPickedMaxLenRef.current = true;
        setMaxModelLen(preflight.recommended_max_model_len);
      }
    }
    setActiveT4Tier(null);
  };

  const switchLifecycleMode = (nextMode: EndpointLifecycleMode) => {
    setLifecycleMode(nextMode);
    if (nextMode === 'always_on') {
      const estDaily = getEstimatedDailyCu(accelerator);
      if (estDaily !== null) {
        const suggested = Math.ceil(estDaily / 5) * 5;
        if (maxDailyCu < suggested) {
          setMaxDailyCu(Math.min(500, suggested));
        }
      }
    } else if (maxDailyCu === 50 && accelerator === 'T4') {
      setMaxDailyCu(4.0);
    }
    setOpenPopover(null);
  };

  const openEditModal = (ep: ModelEndpointRecord) => {
    if (typeof document !== 'undefined' && document.activeElement instanceof HTMLElement) {
      editModalReturnFocusRef.current = document.activeElement;
    }
    setEditingEp(ep);
    setEditMode(ep.lifecycle_mode ?? 'scale_to_zero');
    setEditIdleTtl(ep.idle_ttl_seconds);
    setEditMaxDailyCu(ep.max_daily_cu);
    setEditEngine(ep.engine ?? 'auto');
    setEditModelName(ep.model_name);
    setEditModelFile(ep.model_file ?? '');
    setEditModelRevision(ep.model_revision ?? '');
    setEditQuantization(ep.quantization);
    setEditAccelerator(ep.accelerator);
    setEditFallbackTiers(ep.accelerator_fallback ? [...ep.accelerator_fallback] : []);
    setEditHuntEnabled(Boolean(ep.hunting_config?.enabled));
    setEditHuntMaxSeconds(ep.hunting_config?.max_duration_seconds ?? 1800);
    setEditMaxModelLen(ep.max_model_len ? String(ep.max_model_len) : '');
    const cfg = (ep.engine_config ?? {}) as LlamaCppEngineConfig;
    setEditNGpuLayers(typeof cfg.n_gpu_layers === 'number' ? cfg.n_gpu_layers : -1);
    setEditParallelSlots(typeof cfg.parallel_slots === 'number' ? cfg.parallel_slots : 2);
    setEditKvCacheType(parseKvCacheType(cfg.kv_cache_type) ?? 'f16');
    setEditFlashAttn(typeof cfg.flash_attn === 'boolean' ? cfg.flash_attn : true);
    setEditAllowRiskyDeploy(false);
  };

  const handleSaveEdit = async () => {
    if (!editingEp) return;
    setSavingEdit(true);
    try {
      const payload: Parameters<ApiClient['updateEndpoint']>[1] = {
        lifecycle_mode: editMode,
        idle_ttl_seconds: editIdleTtl,
        max_daily_cu: editMaxDailyCu,
      };
      if (editingEp.state === 'sleeping') {
        if (editEngine !== editingEp.engine) {
          payload.engine = editEngine;
        }
        if (editModelName.trim() && editModelName.trim() !== editingEp.model_name) {
          payload.model_name = editModelName.trim();
        }
        const trimmedFile = editModelFile.trim() || null;
        if (trimmedFile !== (editingEp.model_file ?? null)) {
          payload.model_file = trimmedFile;
        }
        const trimmedRev = editModelRevision.trim() || null;
        if (trimmedRev !== (editingEp.model_revision ?? null)) {
          payload.model_revision = trimmedRev;
        }
        const editIsLlama =
          editEngine === 'llamacpp' || Boolean(trimmedFile?.toLowerCase().endsWith('.gguf'));
        if (!editIsLlama && editQuantization !== editingEp.quantization) {
          payload.quantization = editQuantization;
        }
        if (editIsLlama) {
          const prevCfg = (editingEp.engine_config ?? {}) as LlamaCppEngineConfig;
          const prevNgl = typeof prevCfg.n_gpu_layers === 'number' ? prevCfg.n_gpu_layers : -1;
          const prevSlots = typeof prevCfg.parallel_slots === 'number' ? prevCfg.parallel_slots : 2;
          const prevKv = parseKvCacheType(prevCfg.kv_cache_type) ?? 'f16';
          const prevFa = typeof prevCfg.flash_attn === 'boolean' ? prevCfg.flash_attn : true;
          const llamaCfgChanged =
            editNGpuLayers !== prevNgl ||
            editParallelSlots !== prevSlots ||
            editKvCacheType !== prevKv ||
            editFlashAttn !== prevFa;
          if (llamaCfgChanged) {
            payload.engine_config = {
              n_gpu_layers: editNGpuLayers,
              parallel_slots: editParallelSlots,
              batch_size: typeof prevCfg.batch_size === 'number' ? prevCfg.batch_size : 512,
              ubatch_size: typeof prevCfg.ubatch_size === 'number' ? prevCfg.ubatch_size : 256,
              kv_cache_type: editKvCacheType,
              flash_attn: editFlashAttn,
            };
          }
        }
        if (editAccelerator !== editingEp.accelerator) {
          payload.accelerator = editAccelerator;
        }
        payload.accelerator_fallback = editFallbackTiers;
        payload.hunting_config = {
          enabled: editHuntEnabled,
          inter_tier_cooldown_seconds:
            editingEp.hunting_config?.inter_tier_cooldown_seconds ?? 5,
          round_backoff_seconds:
            editingEp.hunting_config?.round_backoff_seconds ?? [60, 120, 180],
          max_duration_seconds: editHuntMaxSeconds,
        };
        const parsedLen = editMaxModelLen.trim() ? Number(editMaxModelLen.trim()) : null;
        if (parsedLen !== (editingEp.max_model_len ?? null)) {
          payload.max_model_len =
            parsedLen !== null && Number.isFinite(parsedLen) && parsedLen >= 512 ? parsedLen : null;
        }
        if (editAllowRiskyDeploy) {
          payload.allow_risky_deploy = true;
        }
      }
      const updated = await client.updateEndpoint(editingEp.id, payload);
      if (lastCreatedEp?.id === updated.id) setLastCreatedEp(updated);
      setEditingEp(null);
      onNotify(
        'ok',
        locale === 'zh' ? `端点 ${updated.id} 配置已更新` : `Updated endpoint ${updated.id}`
      );
      await onRefresh();
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setSavingEdit(false);
    }
  };

  const commitSlugEdit = () => {
    const cleaned = sanitizeSlug(slugDraft);
    const finalSlug = cleaned || epId || 'ep-model';
    setEpId(finalSlug);
    setSlugDraft(finalSlug);
    setEditingSlug(false);
  };

  const copyText = (text: string, which: 'baseUrl' | 'model' | 'url' | 'code') => {
    void navigator.clipboard?.writeText(text);
    setCopiedTarget(which);
    window.setTimeout(() => {
      setCopiedTarget((cur) => (cur === which ? null : cur));
    }, 1800);
  };

  const openPlaygroundFor = (ep: ModelEndpointRecord) => {
    playgroundSeqRef.current += 1;
    setPlaygroundEpId(ep.id);
    setLastCreatedEp(ep);
    setTesting(false);
    setTestOutput(null);
    setTestError(null);
    setCodeLang(ep.capability === 'llm' ? 'plugin' : 'python');
    if (ep.capability === 'embedding') {
      setTestInput('Linux kernel epoll event loop optimization');
    } else if (ep.capability === 'rerank') {
      setTestInput('Linux epoll tuning');
      setTestDocs(
        'Cooking pasta recipe\nLinux kernel epoll tuning guide\nNginx worker connections'
      );
    } else {
      setTestInput(
        locale === 'zh'
          ? '用三句话解释为什么按需休眠的 GPU 端点更适合中小型业务。'
          : 'In 3 sentences, explain why Scale-to-Zero GPU endpoints fit indie apps.'
      );
    }
    setActiveTab('create');
  };

  const handleCreate = async () => {
    const cleanId = sanitizeSlug(epId);
    if (!cleanId) {
      onNotify(
        'danger',
        locale === 'zh' ? '请输入有效的端点标识（Slug）。' : 'Please provide a valid endpoint slug.'
      );
      return;
    }
    if (slugAlreadyExists) {
      onNotify(
        'danger',
        locale === 'zh'
          ? `端点标识 "${cleanId}" 已存在，请换一个标识。`
          : `Endpoint slug "${cleanId}" already exists.`
      );
      return;
    }
    if (!hasAdminScope) {
      onNotify(
        'danger',
        locale === 'zh'
          ? '当前密钥缺少 endpoints:manage 或 admin 权限，无法创建端点。'
          : 'Creating endpoints requires endpoints:manage or admin scope.'
      );
      return;
    }
    if (!activeAcc) {
      onNotify(
        'danger',
        locale === 'zh'
          ? '请先在左侧「算力平台」页接入一个算力账号后再创建端点。'
          : 'Please connect a platform in Platforms before creating an endpoint.'
      );
      return;
    }
    if (!cleanId || !modelName.trim()) {
      onNotify(
        'danger',
        locale === 'zh' ? '请填写合法的接口路径与模型 ID。' : 'Please provide a valid slug and model ID.'
      );
      return;
    }
    setCreating(true);
    try {
      const preflightMatches =
        Boolean(preflight) &&
        !preflightLoading &&
        preflight?.model_name === modelName.trim() &&
        preflight?.accelerator.toUpperCase() === accelerator.toUpperCase();
      const resolvedFile =
        modelFile ?? (preflightMatches ? preflight?.recommended_model_file ?? null : null);
      const resolvedRevision =
        modelRevision.trim() ||
        (preflightMatches ? preflight?.detected_revision ?? null : null);
      const created = await client.createEndpoint({
        id: cleanId,
        name: epName.trim() || `${displayModelShort} (${accelerator})`,
        capability,
        engine,
        account_id: activeAcc,
        model_name: modelName.trim(),
        model_file: isLlamaCpp ? resolvedFile : null,
        model_revision: resolvedRevision,
        quantization: isLlamaCpp || capability === 'image' ? 'auto' : quantization,
        accelerator,
        accelerator_fallback: fallbackTiers.length > 0 ? fallbackTiers : null,
        hunting_config: huntEnabled
          ? {
              enabled: true,
              inter_tier_cooldown_seconds: 5,
              round_backoff_seconds: [60, 120, 180],
              max_duration_seconds: huntMaxSeconds,
            }
          : null,
        lifecycle_mode: lifecycleMode,
        idle_ttl_seconds: idleTtl,
        max_session_seconds: 3600,
        max_daily_cu: maxDailyCu,
        max_model_len:
          maxModelLen ??
          (preflightMatches ? preflight?.recommended_max_model_len ?? null : null),
        engine_config: isLlamaCpp
          ? ({ ...llamaCppConfig } as Record<string, unknown>)
          : null,
        allow_risky_deploy: allowRiskyDeploy,
      });
      onNotify(
        'ok',
        locale === 'zh'
          ? lifecycleMode === 'always_on'
            ? `常驻端点 ${created.id} 已创建（点击「启动常驻」或发一条测试请求后开始持续保活）`
            : `端点 ${created.id} 已创建（默认休眠 0 CU），现在可直接试跑或复制代码`
          : lifecycleMode === 'always_on'
            ? `Always-on endpoint ${created.id} created. Click Wake or send a test call to start continuous keep-alive.`
            : `Endpoint ${created.id} created (sleeping, 0 CU). Ready to test or copy code.`
      );
      await onRefresh();
      openPlaygroundFor(created);
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setCreating(false);
    }
  };

  const handleRunPlayground = async () => {
    if (!activePlaygroundEp) return;
    const seq = ++playgroundSeqRef.current;
    const targetEp = activePlaygroundEp;
    setTesting(true);
    setTestError(null);
    setTestOutput(null);
    try {
      let res: Record<string, unknown>;
      if (targetEp.capability === 'embedding') {
        res = await client.invokeEndpointEmbeddings(targetEp.id, [testInput]);
      } else if (targetEp.capability === 'rerank') {
        const docs = testDocs
          .split('\n')
          .map((s) => s.trim())
          .filter(Boolean);
        res = await client.invokeEndpointRerank(targetEp.id, testInput, docs);
      } else {
        res = await client.invokeEndpointChat(targetEp.id, testInput);
      }
      if (playgroundSeqRef.current !== seq) return;
      const preview = JSON.stringify(
        res,
        (k, v) =>
          k === 'embedding' && Array.isArray(v) && v.length > 6
            ? [...v.slice(0, 6), `... (${v.length} dims)`]
            : v,
        2
      );
      setTestOutput(preview);
      await onRefresh();
    } catch (err) {
      if (playgroundSeqRef.current !== seq) return;
      const msg = err instanceof Error ? err.message : String(err);
      const isDraining =
        (err instanceof ApiError && err.errorCode === 'ENDPOINT_DRAINING') ||
        msg.includes('ENDPOINT_DRAINING');
      if (isDraining) {
        const retrySec = err instanceof ApiError ? err.retryAfterSeconds : null;
        setTestError(
          locale === 'zh'
            ? retrySec !== null
              ? `端点正在排空释放 GPU，请等待约 ${retrySec} 秒后重试（${msg}）`
              : `端点正在排空释放 GPU，请稍候重试（${msg}）`
            : retrySec !== null
              ? `Endpoint is draining and releasing GPU; retry after ~${retrySec}s (${msg})`
              : `Endpoint is draining and releasing GPU; please retry shortly (${msg})`
        );
      } else {
        setTestError(msg);
      }
      await onRefresh();
    } finally {
      if (playgroundSeqRef.current === seq) {
        setTesting(false);
      }
    }
  };

  const handleWake = async (ep: ModelEndpointRecord) => {
    setEndpointBusy(ep.id, true);
    try {
      const updated = await client.wakeEndpoint(ep.id);
      if (lastCreatedEp?.id === ep.id) setLastCreatedEp(updated);
      onNotify(
        'ok',
        locale === 'zh' ? `端点 ${ep.id} 已预热就绪` : `Endpoint ${ep.id} is now warm`
      );
      await onRefresh();
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setEndpointBusy(ep.id, false);
    }
  };

  const handleSleep = async (ep: ModelEndpointRecord) => {
    setEndpointBusy(ep.id, true);
    try {
      const updated = await client.sleepEndpoint(ep.id);
      if (lastCreatedEp?.id === ep.id) setLastCreatedEp(updated);
      onNotify(
        'ok',
        locale === 'zh' ? `端点 ${ep.id} 已休眠释放（0 CU）` : `Endpoint ${ep.id} slept (0 CU)`
      );
      await onRefresh();
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setEndpointBusy(ep.id, false);
    }
  };

  const handleDelete = async (ep: ModelEndpointRecord) => {
    setEndpointBusy(ep.id, true);
    setConfirmDeleteId(null);
    try {
      await client.deleteEndpoint(ep.id);
      if (playgroundEpId === ep.id) {
        playgroundSeqRef.current += 1;
        setPlaygroundEpId(null);
        setLastCreatedEp(null);
      }
      onNotify(
        'ok',
        locale === 'zh' ? `已删除端点 ${ep.id}` : `Deleted endpoint ${ep.id}`
      );
      await onRefresh();
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setEndpointBusy(ep.id, false);
    }
  };

  // Modal catalog filtering & pagination
  const presetCapCounts = useMemo(() => {
    const counts = { all: ALL_ENDPOINT_PRESETS.length, embedding: 0, rerank: 0, llm: 0, image: 0 };
    for (const p of ALL_ENDPOINT_PRESETS) {
      counts[p.capability] += 1;
    }
    return counts;
  }, []);

  const filteredPresets = useMemo(() => {
    const q = presetSearch.trim().toLowerCase();
    return ALL_ENDPOINT_PRESETS.filter((p) => {
      if (presetCapFilter !== 'all' && p.capability !== presetCapFilter) return false;
      if (presetGpuFilter === 'T4' && !p.t4Fit) return false;
      if (presetGpuFilter === 'L4' && p.accelerator !== 'L4') return false;
      if (presetGpuFilter === 'G4' && p.accelerator !== 'G4') return false;
      if (presetGpuFilter === 'A100' && p.accelerator !== 'A100') return false;
      if (!q) return true;
      return (
        p.shortName.toLowerCase().includes(q) ||
        p.model_name.toLowerCase().includes(q) ||
        p.vendor.toLowerCase().includes(q) ||
        p.descZh.toLowerCase().includes(q) ||
        p.descEn.toLowerCase().includes(q)
      );
    });
  }, [presetCapFilter, presetGpuFilter, presetSearch]);

  const modalPagination = useClientPagination(
    filteredPresets,
    6,
    MODAL_MODEL_PAGE_SIZES,
    `${presetCapFilter}|${presetGpuFilter}|${presetSearch}`
  );
  const endpointsPagination = useClientPagination(endpoints, 10, TABLE_PAGE_SIZES);

  const previewEndpointPath = `/api/v1/endpoints/${sanitizeSlug(epId) || 'ep-model'}/${protocolPath(capability)}`;
  const estWake = estWakeSeconds(accelerator, engine);

  // Reusable inline token button classes
  const brandTokenCls =
    'inline-flex items-center gap-1.5 align-baseline rounded-xl border border-brand-border bg-brand-soft px-3 py-1 text-[18px] sm:text-[19px] font-semibold leading-snug text-brand shadow-xs transition-all hover:border-brand hover:bg-brand-soft/90 active:scale-[0.985] cursor-pointer';
  const neutralTokenCls =
    'inline-flex items-center gap-1.5 align-baseline rounded-xl border border-hairline bg-subtle px-3 py-1 text-[18px] sm:text-[19px] font-semibold leading-snug text-ink transition-all hover:border-brand-border hover:bg-brand-soft/50 hover:text-brand active:scale-[0.985] cursor-pointer';

  return (
    <div className="space-y-5 animate-panel" data-testid="endpoints-e04-root">
      {/* Top Editorial Header + Segmented View Switch */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="space-y-1 min-w-0">
          <h1 className="text-[22px] sm:text-[24px] font-semibold tracking-tight text-ink">
            {activeTab === 'list'
              ? locale === 'zh'
                ? '我的模型端点'
                : 'My Model Endpoints'
              : activePlaygroundEp
                ? locale === 'zh'
                  ? '端点已就绪 · 在线试跑与接入'
                  : 'Endpoint Ready · Live Test & Integration'
                : locale === 'zh'
                  ? '部署常驻或按需模型 API 端点'
                  : 'Deploy Always-On or Scale-to-Zero Model Endpoints'}
          </h1>
          <p className="text-sm text-muted">
            {activeTab === 'list'
              ? locale === 'zh'
                ? '支持 Colab 常驻保活（翻译/轻量 API 免 15 分钟释放）与闲置 0 CU 自动休眠，兼容 OpenAI / Cohere 标准接口'
                : 'Supports Colab Always-On keep-alive (no 15m idle eviction) and Scale-to-Zero auto-sleep, OpenAI / Cohere compatible'
              : activePlaygroundEp
                ? locale === 'zh'
                  ? '发一条真实测试请求验证响应，或直接复制 OpenAI Base URL 与插件配置给翻译插件 / 外部项目'
                  : 'Send a live request to verify serving, or copy OpenAI Base URL and snippets for translation plugins & apps'
                : locale === 'zh'
                  ? '直接填写任意 Hugging Face 模型 ID（自动执行 T4 显存与量化预检）或从实测精选挑一款，一键切换常驻 / 按需休眠'
                  : 'Enter any Hugging Face model ID with live T4 VRAM & quantization pre-flight, or pick a verified T4 preset'}
          </p>
        </div>

        {/* Segmented Switch: Sentence Builder | My Endpoints (N) */}
        <div
          className="inline-flex items-center gap-1 rounded-2xl border border-hairline bg-surface p-1 shadow-xs"
          role="tablist"
          aria-label={locale === 'zh' ? '端点视图切换' : 'Endpoint view switch'}
        >
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'create'}
            data-testid="ep-tab-create"
            onClick={() => {
              setActiveTab('create');
              setPlaygroundEpId(null);
            }}
            className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-sm font-medium transition-all cursor-pointer ${
              activeTab === 'create'
                ? 'bg-brand-soft text-brand shadow-xs'
                : 'text-muted hover:text-ink'
            }`}
          >
            <span>{locale === 'zh' ? '一句话新建端点' : 'New Endpoint'}</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'list'}
            data-testid="ep-tab-list"
            onClick={() => setActiveTab('list')}
            className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-sm font-medium transition-all cursor-pointer ${
              activeTab === 'list'
                ? 'bg-brand-soft text-brand shadow-xs'
                : 'text-muted hover:text-ink'
            }`}
          >
            <span>{locale === 'zh' ? '我的端点' : 'My Endpoints'}</span>
            <span
              className={`inline-flex h-5 min-w-5 items-center justify-center rounded-full px-1.5 font-mono text-xs tabular ${
                activeTab === 'list'
                  ? 'bg-brand text-white'
                  : 'bg-subtle text-secondary'
              }`}
            >
              {endpoints.length}
            </span>
          </button>
        </div>
      </div>

      {/* =====================================================================
          TAB 1A: STEP 1 — NATURAL LANGUAGE SENTENCE BUILDER
         ===================================================================== */}
      {activeTab === 'create' && !activePlaygroundEp && (
        <div className="space-y-4">
          <Card className="overflow-visible">
            <div ref={sentenceCardRef}>
              {/* Stage Top Strip */}
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline px-6 py-3.5">
                <div className="inline-flex items-center gap-2 text-[13px] font-medium text-secondary">
                  <span className="h-2 w-2 rounded-full bg-brand" />
                  <span>
                    {locale === 'zh'
                      ? `自定义 HF 模型 + T4 实时预检 · ${ALL_ENDPOINT_PRESETS.length} 款实测精选`
                      : `Custom HF Model + Live T4 Pre-flight · ${ALL_ENDPOINT_PRESETS.length} Verified Picks`}
                  </span>
                </div>

                <div className="inline-flex max-w-full items-center gap-2 rounded-xl border border-hairline bg-canvas px-3 py-1.5 font-mono text-xs text-secondary">
                  <span className="font-semibold text-brand">POST</span>
                  <span className="truncate">{previewEndpointPath}</span>
                </div>
              </div>

              {/* Primary Custom Hugging Face Model Input + Live Pre-flight Check Card */}
              <div className="border-b border-hairline bg-canvas/55 px-6 sm:px-9 py-4 space-y-3">
                <div className="flex flex-wrap items-center gap-2.5">
                  <div className="relative flex-1 min-w-[260px]">
                    <MagnifyingGlass className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted" />
                    <input
                      type="text"
                      data-testid="ep-hf-model-input"
                      value={modelName}
                      onChange={(e) => {
                        const val = e.target.value;
                        setModelName(val);
                        resetLlamaFormState();
                        if (!userPickedQuantRef.current) {
                          setQuantization('auto');
                        }
                        if (!userPickedMaxLenRef.current) {
                          setMaxModelLen(null);
                        }
                        const tail = val.split('/').pop();
                        if (tail && tail.trim().length >= 2) {
                          const nextSlug = makeUniqueSlug(`ep-${tail}`, endpoints);
                          setEpId(nextSlug);
                          setSlugDraft(nextSlug);
                          setEpName(`${tail.trim()} (${accelerator})`);
                        }
                      }}
                      placeholder={
                        locale === 'zh'
                          ? '直接输入任意 Hugging Face 模型 ID（如 tencent/Hy-MT3-7B-GGUF、tencent/Hy-MT3-1.8B 或 Qwen/Qwen2.5-7B-Instruct-AWQ）'
                          : 'Enter any Hugging Face model ID (e.g. tencent/Hy-MT3-7B-GGUF, tencent/Hy-MT3-1.8B, or Qwen/Qwen2.5-7B-Instruct-AWQ)'
                      }
                      className="h-10 w-full rounded-xl border border-hairline bg-surface pl-9 pr-3 font-mono text-[13.5px] text-ink placeholder:text-muted focus:border-brand focus:outline-none transition-colors"
                    />
                  </div>
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => {
                      setOpenPopover(null);
                      setModelModalOpen(true);
                    }}
                  >
                    {locale === 'zh'
                      ? `T4 已验证精选 (${ALL_ENDPOINT_PRESETS.length})`
                      : `Verified T4 Picks (${ALL_ENDPOINT_PRESETS.length})`}
                  </Button>
                </div>

                {/* Live Pre-flight Status Card */}
                {(preflightLoading || preflight || preflightErr) && (
                  <div
                    data-testid="ep-preflight-card"
                    className={`rounded-xl border px-4 py-3 text-xs space-y-2.5 ${
                      preflight?.status === 'incompatible' || (preflight?.blockers.length ?? 0) > 0
                        ? 'border-danger-border bg-danger-soft/40 text-ink'
                        : (preflight?.risks?.length ?? 0) > 0 || preflight?.status === 'warning'
                          ? 'border-warn/40 bg-warn-soft/35 text-ink'
                          : 'border-ok/35 bg-ok-soft/35 text-ink'
                    }`}
                  >
                    {/* Header Row: Status + Badges + One-Click Apply */}
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-1.5 font-medium">
                        <span data-testid="ep-preflight-status">
                          {preflightLoading
                            ? locale === 'zh'
                              ? '正在向 Hugging Face 探测模型格式、GGUF 元数据与显存预算…'
                              : 'Probing Hugging Face formats, GGUF metadata & VRAM budget…'
                            : preflightErr
                              ? locale === 'zh'
                                ? `预检暂不可用：${preflightErr}`
                                : `Pre-flight unavailable: ${preflightErr}`
                              : preflight?.status === 'incompatible' ||
                                  (preflight?.blockers.length ?? 0) > 0
                                ? locale === 'zh'
                                  ? `不可在 ${preflight?.accelerator ?? accelerator} 部署（确定性拦截）`
                                  : `Incompatible with ${preflight?.accelerator ?? accelerator} (blocked)`
                                : (preflight?.risks?.length ?? 0) > 0
                                  ? locale === 'zh'
                                    ? `${preflight?.accelerator ?? accelerator} 存在非确定性风险（可勾选试部署）`
                                    : `${preflight?.accelerator ?? accelerator} has trial-deploy risks`
                                  : preflight?.status === 'warning'
                                    ? locale === 'zh'
                                      ? `${preflight.accelerator} 可部署（附显存与上下文保护）`
                                      : `Compatible with ${preflight.accelerator} (with guardrails)`
                                    : locale === 'zh'
                                      ? `${preflight?.accelerator ?? accelerator} 预检通过 · 可安全部署`
                                      : `Pre-flight passed on ${preflight?.accelerator ?? accelerator}`}
                        </span>
                        {preflight?.verification_status && (
                          <Badge
                            tone={verificationTone(preflight.verification_status)}
                            mono={false}
                            data-testid="ep-verification-badge"
                          >
                            {formatVerificationStatus(preflight.verification_status, locale)}
                          </Badge>
                        )}
                        {preflight?.resolved_engine && (
                          <Badge tone="brand" data-testid="ep-resolved-engine-badge">
                            {preflight.resolved_engine}
                          </Badge>
                        )}
                        {preflight?.detected_formats && preflight.detected_formats.length > 0 && (
                          <Badge tone="neutral">
                            {preflight.detected_formats.join(' / ').toUpperCase()}
                          </Badge>
                        )}
                        {preflight?.detected_quantization && !isLlamaCpp && (
                          <Badge tone="neutral">HF: {preflight.detected_quantization}</Badge>
                        )}
                        {preflight?.detected_revision && (
                          <Badge tone="neutral">
                            rev:{preflight.detected_revision.slice(0, 8)}
                          </Badge>
                        )}
                        {preflight?.recommended_max_model_len != null && (
                          <Badge tone="brand">ctx={preflight.recommended_max_model_len}</Badge>
                        )}
                      </div>

                      {preflight &&
                        preflight.blockers.length === 0 &&
                        ((preflight.resolved_engine === 'llamacpp' &&
                          (preflight.recommended_model_file !== selectedModelFile ||
                            (preflight.recommended_max_model_len != null &&
                              preflight.recommended_max_model_len !== maxModelLen) ||
                            (preflight.detected_revision && !modelRevision.trim()))) ||
                          (preflight.resolved_engine !== 'llamacpp' &&
                            (preflight.recommended_quantization !== quantization ||
                              (preflight.recommended_max_model_len != null &&
                                preflight.recommended_max_model_len !== maxModelLen)))) && (
                          <Button
                            variant="secondary"
                            size="sm"
                            data-testid="ep-apply-recommended-btn"
                            onClick={applyPreflightRecommendations}
                          >
                            {locale === 'zh' ? '一键应用推荐参数' : 'Apply Recommended'}
                          </Button>
                        )}
                    </div>

                    {/* Explainable Auto-Routing Reason */}
                    {preflight?.routing_reason && (
                      <div
                        data-testid="ep-routing-reason"
                        className="text-secondary leading-relaxed"
                      >
                        <span className="font-medium text-ink">
                          {locale === 'zh' ? '引擎路由说明：' : 'Routing reason: '}
                        </span>
                        {preflight.routing_reason}
                      </div>
                    )}

                    {/* Structured VRAM Breakdown Strip */}
                    {preflight?.vram_breakdown ? (
                      <div
                        data-testid="ep-vram-breakdown"
                        className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-lg border border-hairline/70 bg-surface/75 px-3 py-1.5 font-mono text-[11.5px] text-secondary tabular"
                      >
                        <span>
                          {locale === 'zh' ? 'GPU 权重' : 'GPU Weights'}:{' '}
                          <strong className="text-ink">
                            {preflight.vram_breakdown.weights_gpu_gb.toFixed(2)} GiB
                          </strong>
                          {preflight.vram_breakdown.weights_total_gb -
                            preflight.vram_breakdown.weights_gpu_gb >
                            0.05 && (
                            <span className="text-warn">
                              {' '}
                              (+
                              {(
                                preflight.vram_breakdown.weights_total_gb -
                                preflight.vram_breakdown.weights_gpu_gb
                              ).toFixed(2)}{' '}
                              GiB CPU)
                            </span>
                          )}
                        </span>
                        <span>
                          KV Cache:{' '}
                          <strong className="text-ink">
                            {preflight.vram_breakdown.kv_cache_gb.toFixed(2)} GiB
                          </strong>
                        </span>
                        <span>
                          {locale === 'zh' ? '运行时+缓冲' : 'Runtime+Buf'}:{' '}
                          <strong className="text-ink">
                            {(
                              preflight.vram_breakdown.cuda_runtime_gb +
                              preflight.vram_breakdown.compute_buffer_gb
                            ).toFixed(2)}{' '}
                            GiB
                          </strong>
                        </span>
                        <span>
                          {locale === 'zh' ? '预计总显存' : 'Est. Total'}:{' '}
                          <strong className="text-ink">
                            {preflight.vram_breakdown.total_vram_gb.toFixed(2)} /{' '}
                            {preflight.vram_breakdown.usable_vram_gb.toFixed(1)} GiB
                          </strong>
                        </span>
                        <span
                          className={
                            preflight.vram_breakdown.headroom_gb < 0.8
                              ? 'text-danger font-semibold'
                              : preflight.vram_breakdown.headroom_gb < 2.0
                                ? 'text-warn font-semibold'
                                : 'text-ok font-semibold'
                          }
                        >
                          {locale === 'zh' ? '预计剩余' : 'Headroom'}:{' '}
                          {preflight.vram_breakdown.headroom_gb >= 0 ? '+' : ''}
                          {preflight.vram_breakdown.headroom_gb.toFixed(2)} GiB
                        </span>
                      </div>
                    ) : (
                      preflight?.estimated_weights_gb != null && (
                        <div className="font-mono text-[11.5px] text-secondary tabular">
                          {locale === 'zh'
                            ? `权重 ~${preflight.estimated_weights_gb} GiB / 总计 ~${preflight.estimated_total_vram_gb ?? preflight.estimated_weights_gb} GiB (可用 ${preflight.usable_vram_gb} GiB)`
                            : `Weights ~${preflight.estimated_weights_gb} GiB / Total ~${preflight.estimated_total_vram_gb ?? preflight.estimated_weights_gb} GiB (${preflight.usable_vram_gb} GiB usable)`}
                        </div>
                      )
                    )}

                    {/* T4 Dynamic 4-Tier Strategy Recommendations */}
                    {preflight?.t4_recommendations && preflight.t4_recommendations.length > 0 && (
                      <div className="space-y-1.5" data-testid="ep-t4-recommendations">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="text-[11.5px] font-medium text-secondary">
                            {locale === 'zh' ? 'T4 智能推荐策略：' : 'T4 Strategy Presets:'}
                          </span>
                          {preflight.t4_recommendations.map((rec) => {
                            const isPicked = activeT4Tier === rec.tier;
                            return (
                              <button
                                key={rec.tier}
                                type="button"
                                data-testid={`t4-tier-${rec.tier}`}
                                onClick={() => applyT4Profile(rec)}
                                title={rec.performance_note || rec.label}
                                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[11.5px] transition-all cursor-pointer ${
                                  isPicked
                                    ? 'border-brand bg-brand-soft text-brand font-semibold shadow-xs'
                                    : 'border-hairline bg-surface text-ink hover:border-brand-border hover:bg-brand-soft/40'
                                }`}
                              >
                                <span>{formatT4StrategyTier(rec.tier, locale)}</span>
                                <span className="font-mono text-[11px] opacity-80">
                                  {rec.quant_type} · ctx {rec.max_model_len}
                                </span>
                                {rec.requires_risky_override && (
                                  <span className="text-warn font-medium">
                                    {locale === 'zh' ? '试部署' : 'risk'}
                                  </span>
                                )}
                              </button>
                            );
                          })}
                        </div>
                        {activeT4Tier &&
                          (() => {
                            const activeRec = preflight.t4_recommendations?.find(
                              (r) => r.tier === activeT4Tier
                            );
                            if (!activeRec) return null;
                            return (
                              <div className="text-[11.5px] text-secondary">
                                <span className="font-medium text-ink">{activeRec.label}：</span>
                                {activeRec.performance_note} (VRAM ~
                                {activeRec.estimated_total_vram_gb.toFixed(2)} GiB,{' '}
                                {locale === 'zh' ? '余量' : 'headroom'}{' '}
                                {activeRec.headroom_gb >= 0 ? '+' : ''}
                                {activeRec.headroom_gb.toFixed(2)} GiB)
                              </div>
                            );
                          })()}
                      </div>
                    )}

                    {/* GGUF Quantization Variants Selector */}
                    {preflight?.gguf_variants && preflight.gguf_variants.length > 0 && (
                      <div className="space-y-1.5" data-testid="ep-gguf-variants">
                        <div className="flex items-center justify-between text-[11.5px]">
                          <span className="font-medium text-secondary">
                            {locale === 'zh'
                              ? `仓库可用 GGUF 量化文件（${preflight.gguf_variants.length} 个，点击切换）：`
                              : `Available GGUF Quantizations (${preflight.gguf_variants.length}, click to select):`}
                          </span>
                          {selectedModelFile && (
                            <span className="font-mono text-[11px] text-brand truncate max-w-[260px]">
                              {formatShortFileName(selectedModelFile)}
                            </span>
                          )}
                        </div>
                        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
                          {preflight.gguf_variants.map((v) => {
                            const isSelected = selectedModelFile === v.model_file;
                            const disabled = !v.shards_complete;
                            return (
                              <button
                                key={v.model_file}
                                type="button"
                                disabled={disabled}
                                data-testid={`gguf-variant-${v.quant_type}`}
                                onClick={() => {
                                  userPickedFileRef.current = true;
                                  setModelFile(v.model_file);
                                  if (engine !== 'auto' && engine !== 'llamacpp') {
                                    setEngine('llamacpp');
                                  }
                                  setActiveT4Tier(null);
                                  setAllowRiskyDeploy(false);
                                  if (
                                    !userPickedMaxLenRef.current &&
                                    v.recommended_max_model_len != null
                                  ) {
                                    setMaxModelLen(v.recommended_max_model_len);
                                  }
                                }}
                                className={`rounded-xl border p-2.5 text-left transition-all cursor-pointer disabled:opacity-55 disabled:cursor-not-allowed ${
                                  isSelected
                                    ? 'border-brand bg-brand-soft/65 shadow-xs'
                                    : 'border-hairline bg-surface hover:border-brand-border hover:bg-brand-soft/30'
                                }`}
                              >
                                <div className="flex items-center justify-between gap-1.5">
                                  <div className="flex items-center gap-1.5 min-w-0">
                                    <span className="font-mono text-xs font-semibold text-ink">
                                      {v.quant_type}
                                    </span>
                                    {v.shard_count > 1 && (
                                      <Badge tone="neutral">
                                        {locale === 'zh'
                                          ? `${v.shard_count} 分片`
                                          : `${v.shard_count} shards`}
                                      </Badge>
                                    )}
                                  </div>
                                  <Badge
                                    tone={verificationTone(v.verification_status)}
                                    mono={false}
                                  >
                                    {formatVerificationStatus(v.verification_status, locale)}
                                  </Badge>
                                </div>
                                <div className="mt-1 truncate font-mono text-[11px] text-muted">
                                  {formatShortFileName(v.model_file)}
                                </div>
                                <div className="mt-1.5 flex flex-wrap items-center justify-between gap-1 font-mono text-[11px] text-secondary tabular">
                                  <span>
                                    {locale === 'zh' ? '文件' : 'File'} {v.size_gb.toFixed(2)} GiB
                                  </span>
                                  {v.estimated_total_vram_gb != null && (
                                    <span>
                                      VRAM ~{v.estimated_total_vram_gb.toFixed(1)}G
                                      {v.headroom_gb != null
                                        ? ` (${v.headroom_gb >= 0 ? '+' : ''}${v.headroom_gb.toFixed(1)}G)`
                                        : ''}
                                    </span>
                                  )}
                                </div>
                                <div className="mt-0.5 flex items-center justify-between font-mono text-[11px] text-muted">
                                  <span>
                                    {v.recommended_max_model_len != null
                                      ? locale === 'zh'
                                        ? `推荐 ctx ${v.recommended_max_model_len}`
                                        : `Safe ctx ${v.recommended_max_model_len}`
                                      : locale === 'zh'
                                        ? '需降 ctx / offload'
                                        : 'Needs lower ctx / offload'}
                                  </span>
                                  {!v.shards_complete && (
                                    <span className="text-danger">
                                      {locale === 'zh' ? '分片缺失' : 'Missing shards'}
                                    </span>
                                  )}
                                </div>
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    )}

                    {/* Auxiliary Files Note (mmproj / imatrix / adapters) */}
                    {preflight?.auxiliary_files && preflight.auxiliary_files.length > 0 && (
                      <div className="text-[11.5px] text-muted">
                        {locale === 'zh'
                          ? `已自动分离 ${preflight.auxiliary_files.length} 个辅助文件（非主权重）：`
                          : `Separated ${preflight.auxiliary_files.length} auxiliary file(s): `}
                        <span className="font-mono">
                          {preflight.auxiliary_files
                            .slice(0, 3)
                            .map((f) => `${formatShortFileName(f.path)} (${f.kind})`)
                            .join(', ')}
                        </span>
                      </div>
                    )}

                    {/* Deterministic Blockers (Non-bypassable) */}
                    {preflight?.blockers.map((b, idx) => (
                      <div key={`blk-${idx}`} className="text-danger leading-relaxed">
                        <strong>[{b.code}]</strong> {b.message}
                        {b.suggestion ? ` — ${b.suggestion}` : ''}
                      </div>
                    ))}

                    {/* Non-deterministic Trial-Deploy Risks (Opt-in checkbox) */}
                    {preflight && preflight.risks && preflight.risks.length > 0 && (
                      <div className="space-y-1.5 rounded-lg border border-warn/40 bg-surface/80 p-2.5">
                        {preflight.risks.map((r, idx) => (
                          <div key={`risk-${idx}`} className="text-warn leading-relaxed">
                            <strong>[{r.code}]</strong> {r.message}
                            {r.suggestion ? ` — ${r.suggestion}` : ''}
                          </div>
                        ))}
                        {preflight.blockers.length === 0 && (
                          <label className="mt-1 flex items-center gap-2 text-xs font-medium text-ink cursor-pointer">
                            <input
                              type="checkbox"
                              data-testid="ep-allow-risky-checkbox"
                              checked={allowRiskyDeploy}
                              onChange={(e) => setAllowRiskyDeploy(e.target.checked)}
                              className="h-4 w-4 rounded border-hairline accent-brand cursor-pointer"
                            />
                            <span>
                              {locale === 'zh'
                                ? '我已知晓上述非确定性风险，允许尝试试部署（不会绕过确定性格式/架构拦截）'
                                : 'I understand these non-deterministic risks and opt in to a trial deployment'}
                            </span>
                          </label>
                        )}
                      </div>
                    )}

                    {/* Warnings */}
                    {preflight?.warnings.map((w, idx) => (
                      <div key={`warn-${idx}`} className="text-secondary leading-relaxed">
                        <strong>[{w.code}]</strong> {w.message}
                        {w.suggestion ? ` — ${w.suggestion}` : ''}
                      </div>
                    ))}

                    {/* Actionable OOM Suggestions */}
                    {preflight?.oom_suggestions && preflight.oom_suggestions.length > 0 && (
                      <div
                        data-testid="ep-oom-suggestions"
                        className="rounded-lg border border-hairline bg-surface/75 px-3 py-2 space-y-1"
                      >
                        <div className="font-medium text-ink">
                          {locale === 'zh'
                            ? '可执行显存优化建议：'
                            : 'Actionable VRAM Optimization Suggestions:'}
                        </div>
                        <ul className="list-disc pl-4 space-y-0.5 text-secondary">
                          {preflight.oom_suggestions.map((tip, idx) => (
                            <li key={`oom-${idx}`}>{tip}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </div>
                )}
              </div>

              {/* Four-line Breathing Natural Language Sentence */}
              <div className="px-6 sm:px-9 py-7 sm:py-8">
                {locale === 'zh' ? (
                  <div
                    className="space-y-4 text-[21px] sm:text-[23px] font-medium leading-[1.85] tracking-[-0.015em] text-ink"
                    data-testid="sentence-builder-prose"
                  >
                    {/* Line 1: Model + Protocol */}
                    <div className="flex flex-wrap items-center gap-x-2.5 gap-y-2">
                      <span>我想把</span>

                      {/* Model Token -> Centered 35-Model Modal */}
                      <button
                        type="button"
                        data-testid="token-model"
                        onClick={() => {
                          setOpenPopover(null);
                          setModelModalOpen(true);
                        }}
                        className={brandTokenCls}
                      >
                        <ModelBrandLogo
                          logoKey={resolveLogoKeyForModelId(modelName)}
                          size="xs"
                        />
                        <span>{displayModelShort}</span>
                        <CaretDown className="h-3.5 w-3.5 opacity-75" weight="bold" />
                      </button>

                      <span>部署为</span>

                      {/* Protocol Token + Popover */}
                      <span className="relative inline-flex" data-ep-popover-anchor>
                        <button
                          type="button"
                          data-testid="token-protocol"
                          onClick={() =>
                            setOpenPopover((p) => (p === 'protocol' ? null : 'protocol'))
                          }
                          className={neutralTokenCls}
                        >
                          <span>{protocolLabel(capability, locale)}</span>
                          <CaretDown className="h-3.5 w-3.5 text-muted" weight="bold" />
                        </button>

                        {openPopover === 'protocol' && (
                          <div
                            className="absolute left-0 top-[calc(100%+8px)] z-40 w-[320px] rounded-2xl border border-hairline bg-elevated p-2 shadow-popover animate-panel"
                            role="listbox"
                          >
                            {PROTOCOL_OPTIONS.map((opt) => {
                              const selected = opt.id === capability;
                              return (
                                <button
                                  key={opt.id}
                                  type="button"
                                  onClick={() => {
                                    setCapability(opt.id);
                                    setOpenPopover(null);
                                  }}
                                  className={`w-full rounded-xl px-3 py-2.5 text-left transition-colors cursor-pointer ${
                                    selected
                                      ? 'bg-brand-soft text-brand'
                                      : 'hover:bg-subtle text-ink'
                                  }`}
                                >
                                  <div className="flex items-center justify-between gap-2 text-sm font-semibold">
                                    <span>{opt.zh}</span>
                                    <span className="font-mono text-xs opacity-75">
                                      /{opt.pathSuffix}
                                    </span>
                                  </div>
                                  <div className="mt-0.5 text-xs text-muted">{opt.hintZh}</div>
                                </button>
                              );
                            })}
                          </div>
                        )}
                      </span>

                      <span>，</span>
                    </div>

                    {/* Line 2: Endpoint Slug */}
                    <div className="flex flex-wrap items-center gap-x-2.5 gap-y-2">
                      <span>接口路径叫做</span>

                      {editingSlug ? (
                        <input
                          ref={slugInputRef}
                          type="text"
                          data-testid="token-slug-input"
                          value={slugDraft}
                          onChange={(e) => setSlugDraft(e.target.value)}
                          onBlur={commitSlugEdit}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') {
                              e.preventDefault();
                              commitSlugEdit();
                            }
                          }}
                          className="h-10 min-w-[240px] max-w-full rounded-xl border border-brand bg-surface px-3 font-mono text-[17px] font-medium text-ink shadow-xs focus:outline-none"
                        />
                      ) : (
                        <button
                          type="button"
                          data-testid="token-slug"
                          onClick={() => {
                            setOpenPopover(null);
                            setSlugDraft(epId);
                            setEditingSlug(true);
                          }}
                          className="inline-flex items-center gap-2 rounded-xl border border-dashed border-border-strong bg-canvas px-3 py-1 font-mono text-[17px] font-medium leading-snug text-ink transition-all hover:border-brand hover:bg-brand-soft/40 hover:text-brand cursor-pointer"
                        >
                          <span>{epId}</span>
                          <PencilSimple className="h-4 w-4 text-muted" />
                        </button>
                      )}

                      <span>；</span>
                      {slugAlreadyExists && (
                        <Badge tone="warn" mono={false}>
                          已存在同名路径，请点击微调
                        </Badge>
                      )}
                    </div>

                    {/* Line 3: Always-On vs Scale-to-Zero Mode + Idle TTL */}
                    <div className="flex flex-wrap items-center gap-x-2.5 gap-y-2">
                      <span>运行模式选择</span>

                      <span className="relative inline-flex" data-ep-popover-anchor>
                        <button
                          type="button"
                          data-testid="token-mode"
                          onClick={() => setOpenPopover((p) => (p === 'mode' ? null : 'mode'))}
                          className={brandTokenCls}
                        >
                          <span>
                            {lifecycleMode === 'always_on' ? 'Colab 常驻运行' : '按需休眠 (0 CU)'}
                          </span>
                          <CaretDown className="h-3.5 w-3.5 opacity-75" weight="bold" />
                        </button>

                        {openPopover === 'mode' && (
                          <div
                            className="absolute left-0 top-[calc(100%+8px)] z-40 w-[300px] rounded-2xl border border-hairline bg-elevated p-2 shadow-popover animate-panel"
                            role="listbox"
                          >
                            <button
                              type="button"
                              onClick={() => switchLifecycleMode('always_on')}
                              className={`w-full rounded-xl px-3 py-2.5 text-left transition-colors cursor-pointer ${
                                lifecycleMode === 'always_on'
                                  ? 'bg-brand-soft text-brand'
                                  : 'hover:bg-subtle text-ink'
                              }`}
                            >
                              <div className="flex items-center justify-between text-sm font-semibold">
                                <span>Colab 常驻运行 (Always-On)</span>
                                {lifecycleMode === 'always_on' && (
                                  <Check className="h-3.5 w-3.5" weight="bold" />
                                )}
                              </div>
                              <div className="text-xs text-muted">
                                不因闲置释放 · 定时保活 + 12h 掉线自愈 · 适合翻译/轻量 API
                              </div>
                            </button>
                            <button
                              type="button"
                              onClick={() => switchLifecycleMode('scale_to_zero')}
                              className={`w-full rounded-xl px-3 py-2.5 text-left transition-colors cursor-pointer ${
                                lifecycleMode === 'scale_to_zero'
                                  ? 'bg-brand-soft text-brand'
                                  : 'hover:bg-subtle text-ink'
                              }`}
                            >
                              <div className="flex items-center justify-between text-sm font-semibold">
                                <span>按需休眠 (Scale-to-Zero)</span>
                                {lifecycleMode === 'scale_to_zero' && (
                                  <Check className="h-3.5 w-3.5" weight="bold" />
                                )}
                              </div>
                              <div className="text-xs text-muted">
                                无人调用超时自动归零 0 CU · 请求到达自动冷启动
                              </div>
                            </button>
                          </div>
                        )}
                      </span>

                      {lifecycleMode === 'scale_to_zero' ? (
                        <>
                          <span>，无人调用超过</span>
                          <span className="relative inline-flex" data-ep-popover-anchor>
                            <button
                              type="button"
                              data-testid="token-idle"
                              onClick={() => setOpenPopover((p) => (p === 'idle' ? null : 'idle'))}
                              className={brandTokenCls}
                            >
                              <span>{formatIdleLabel(idleTtl, locale)}</span>
                              <CaretDown className="h-3.5 w-3.5 opacity-75" weight="bold" />
                            </button>

                            {openPopover === 'idle' && (
                              <div
                                className="absolute left-0 top-[calc(100%+8px)] z-40 w-[260px] rounded-2xl border border-hairline bg-elevated p-2 shadow-popover animate-panel"
                                role="listbox"
                              >
                                {IDLE_TTL_OPTIONS.map((opt) => {
                                  const selected = idleTtl === opt.seconds;
                                  return (
                                    <button
                                      key={opt.seconds}
                                      type="button"
                                      onClick={() => {
                                        setIdleTtl(opt.seconds);
                                        setOpenPopover(null);
                                      }}
                                      className={`w-full rounded-xl px-3 py-2 text-left transition-colors cursor-pointer ${
                                        selected
                                          ? 'bg-brand-soft text-brand'
                                          : 'hover:bg-subtle text-ink'
                                      }`}
                                    >
                                      <div className="flex items-center justify-between text-sm font-semibold">
                                        <span>{opt.zh}</span>
                                        {selected && <Check className="h-3.5 w-3.5" weight="bold" />}
                                      </div>
                                      <div className="text-xs text-muted">{opt.hintZh}</div>
                                    </button>
                                  );
                                })}
                              </div>
                            )}
                          </span>
                          <span>自动休眠回</span>
                          <span className="inline-flex items-center rounded-xl border border-ok/25 bg-ok-soft px-2.5 py-0.5 font-mono text-[17px] font-semibold text-ok">
                            0 CU
                          </span>
                          <span>，</span>
                        </>
                      ) : (
                        <>
                          <span>（定时保活 + 掉线自愈，</span>
                          <span
                            data-testid="ep-daily-burn-estimate"
                            className="inline-flex items-center rounded-xl border border-warn/30 bg-warn-soft/50 px-2.5 py-0.5 font-mono text-[15px] font-semibold text-ink"
                          >
                            {accelerator} {formatEstDailyCu(accelerator, locale)}
                          </span>
                          <span>），</span>
                        </>
                      )}
                    </div>

                    {/* Line 4: Daily CU Cap */}
                    <div className="flex flex-wrap items-center gap-x-2.5 gap-y-2">
                      <span>每天算力消耗最多不超过</span>

                      <span className="relative inline-flex" data-ep-popover-anchor>
                        <button
                          type="button"
                          data-testid="token-cu"
                          onClick={() => {
                            setCustomCuInput(String(maxDailyCu));
                            setOpenPopover((p) => (p === 'cu' ? null : 'cu'));
                          }}
                          className={brandTokenCls}
                        >
                          <span className="font-mono tabular">
                            {Number.isInteger(maxDailyCu) ? maxDailyCu : maxDailyCu.toFixed(1)} CU
                          </span>
                          <CaretDown className="h-3.5 w-3.5 opacity-75" weight="bold" />
                        </button>

                        {openPopover === 'cu' && (
                          <div
                            className="absolute left-0 top-[calc(100%+8px)] z-40 w-[264px] rounded-2xl border border-hairline bg-elevated p-2 shadow-popover animate-panel"
                            role="listbox"
                          >
                            {DAILY_CU_OPTIONS.map((opt) => {
                              const selected = maxDailyCu === opt.value;
                              return (
                                <button
                                  key={opt.value}
                                  type="button"
                                  onClick={() => {
                                    setMaxDailyCu(opt.value);
                                    setOpenPopover(null);
                                  }}
                                  className={`w-full rounded-xl px-3 py-2 text-left transition-colors cursor-pointer ${
                                    selected
                                      ? 'bg-brand-soft text-brand'
                                      : 'hover:bg-subtle text-ink'
                                  }`}
                                >
                                  <div className="flex items-center justify-between text-sm font-semibold">
                                    <span className="font-mono">{opt.zh}</span>
                                    {selected && <Check className="h-3.5 w-3.5" weight="bold" />}
                                  </div>
                                  <div className="text-xs text-muted">{opt.hintZh}</div>
                                </button>
                              );
                            })}
                            <div className="mt-1.5 flex items-center gap-1.5 border-t border-hairline px-2 pt-2">
                              <input
                                type="number"
                                min={0.5}
                                max={500}
                                step={0.5}
                                value={customCuInput}
                                onChange={(e) => setCustomCuInput(e.target.value)}
                                placeholder="自定义 CU"
                                className="h-8 w-full rounded-lg border border-hairline bg-canvas px-2.5 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                              />
                              <Button
                                size="sm"
                                variant="secondary"
                                onClick={() => {
                                  const n = Number(customCuInput);
                                  if (Number.isFinite(n) && n >= 0.5 && n <= 500) {
                                    setMaxDailyCu(n);
                                    setOpenPopover(null);
                                  }
                                }}
                              >
                                应用
                              </Button>
                            </div>
                          </div>
                        )}
                      </span>

                      <span>。</span>
                    </div>
                  </div>
                ) : (
                  /* English Natural Language Sentence */
                  <div
                    className="space-y-4 text-[21px] sm:text-[23px] font-medium leading-[1.85] tracking-[-0.015em] text-ink"
                    data-testid="sentence-builder-prose"
                  >
                    <div className="flex flex-wrap items-center gap-x-2.5 gap-y-2">
                      <span>Deploy</span>
                      <button
                        type="button"
                        data-testid="token-model"
                        onClick={() => {
                          setOpenPopover(null);
                          setModelModalOpen(true);
                        }}
                        className={brandTokenCls}
                      >
                        <ModelBrandLogo
                          logoKey={resolveLogoKeyForModelId(modelName)}
                          size="xs"
                        />
                        <span>{displayModelShort}</span>
                        <CaretDown className="h-3.5 w-3.5 opacity-75" weight="bold" />
                      </button>
                      <span>{capability === 'embedding' ? 'as an' : 'as a'}</span>
                      <span className="relative inline-flex" data-ep-popover-anchor>
                        <button
                          type="button"
                          data-testid="token-protocol"
                          onClick={() =>
                            setOpenPopover((p) => (p === 'protocol' ? null : 'protocol'))
                          }
                          className={neutralTokenCls}
                        >
                          <span>{protocolLabel(capability, locale)}</span>
                          <CaretDown className="h-3.5 w-3.5 text-muted" weight="bold" />
                        </button>
                        {openPopover === 'protocol' && (
                          <div className="absolute left-0 top-[calc(100%+8px)] z-40 w-[320px] rounded-2xl border border-hairline bg-elevated p-2 shadow-popover animate-panel">
                            {PROTOCOL_OPTIONS.map((opt) => (
                              <button
                                key={opt.id}
                                type="button"
                                onClick={() => {
                                  setCapability(opt.id);
                                  setOpenPopover(null);
                                }}
                                className={`w-full rounded-xl px-3 py-2.5 text-left transition-colors cursor-pointer ${
                                  opt.id === capability
                                    ? 'bg-brand-soft text-brand'
                                    : 'hover:bg-subtle text-ink'
                                }`}
                              >
                                <div className="flex items-center justify-between text-sm font-semibold">
                                  <span>{opt.en}</span>
                                  <span className="font-mono text-xs opacity-75">
                                    /{opt.pathSuffix}
                                  </span>
                                </div>
                                <div className="mt-0.5 text-xs text-muted">{opt.hintEn}</div>
                              </button>
                            ))}
                          </div>
                        )}
                      </span>
                    </div>

                    <div className="flex flex-wrap items-center gap-x-2.5 gap-y-2">
                      <span>at path</span>
                      {editingSlug ? (
                        <input
                          ref={slugInputRef}
                          type="text"
                          data-testid="token-slug-input"
                          value={slugDraft}
                          onChange={(e) => setSlugDraft(e.target.value)}
                          onBlur={commitSlugEdit}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') {
                              e.preventDefault();
                              commitSlugEdit();
                            }
                          }}
                          className="h-10 min-w-[240px] max-w-full rounded-xl border border-brand bg-surface px-3 font-mono text-[17px] font-medium text-ink shadow-xs focus:outline-none"
                        />
                      ) : (
                        <button
                          type="button"
                          data-testid="token-slug"
                          onClick={() => {
                            setOpenPopover(null);
                            setSlugDraft(epId);
                            setEditingSlug(true);
                          }}
                          className="inline-flex items-center gap-2 rounded-xl border border-dashed border-border-strong bg-canvas px-3 py-1 font-mono text-[17px] font-medium leading-snug text-ink transition-all hover:border-brand hover:bg-brand-soft/40 hover:text-brand cursor-pointer"
                        >
                          <span>{epId}</span>
                          <PencilSimple className="h-4 w-4 text-muted" />
                        </button>
                      )}
                      <span>;</span>
                      {slugAlreadyExists && (
                        <Badge tone="warn" mono={false}>
                          Slug already exists
                        </Badge>
                      )}
                    </div>

                    <div className="flex flex-wrap items-center gap-x-2.5 gap-y-2">
                      <span>running in</span>
                      <span className="relative inline-flex" data-ep-popover-anchor>
                        <button
                          type="button"
                          data-testid="token-mode"
                          onClick={() => setOpenPopover((p) => (p === 'mode' ? null : 'mode'))}
                          className={brandTokenCls}
                        >
                          <span>
                            {lifecycleMode === 'always_on' ? 'Always-On' : 'Scale-to-Zero'}
                          </span>
                          <CaretDown className="h-3.5 w-3.5 opacity-75" weight="bold" />
                        </button>
                        {openPopover === 'mode' && (
                          <div className="absolute left-0 top-[calc(100%+8px)] z-40 w-[300px] rounded-2xl border border-hairline bg-elevated p-2 shadow-popover animate-panel">
                            <button
                              type="button"
                              onClick={() => switchLifecycleMode('always_on')}
                              className={`w-full rounded-xl px-3 py-2 text-left cursor-pointer ${
                                lifecycleMode === 'always_on'
                                  ? 'bg-brand-soft text-brand'
                                  : 'hover:bg-subtle text-ink'
                              }`}
                            >
                              <div className="text-sm font-semibold">Always-On (Colab)</div>
                              <div className="text-xs text-muted">
                                Keep-alive pings + auto self-heal; no idle eviction
                              </div>
                            </button>
                            <button
                              type="button"
                              onClick={() => switchLifecycleMode('scale_to_zero')}
                              className={`w-full rounded-xl px-3 py-2 text-left cursor-pointer ${
                                lifecycleMode === 'scale_to_zero'
                                  ? 'bg-brand-soft text-brand'
                                  : 'hover:bg-subtle text-ink'
                              }`}
                            >
                              <div className="text-sm font-semibold">Scale-to-Zero</div>
                              <div className="text-xs text-muted">
                                Auto-sleep to 0 CU when idle
                              </div>
                            </button>
                          </div>
                        )}
                      </span>
                      {lifecycleMode === 'scale_to_zero' ? (
                        <>
                          <span>mode, sleeping after</span>
                          <span className="relative inline-flex" data-ep-popover-anchor>
                            <button
                              type="button"
                              data-testid="token-idle"
                              onClick={() => setOpenPopover((p) => (p === 'idle' ? null : 'idle'))}
                              className={brandTokenCls}
                            >
                              <span>{formatIdleLabel(idleTtl, locale)}</span>
                              <CaretDown className="h-3.5 w-3.5 opacity-75" weight="bold" />
                            </button>
                            {openPopover === 'idle' && (
                              <div className="absolute left-0 top-[calc(100%+8px)] z-40 w-[260px] rounded-2xl border border-hairline bg-elevated p-2 shadow-popover animate-panel">
                                {IDLE_TTL_OPTIONS.map((opt) => (
                                  <button
                                    key={opt.seconds}
                                    type="button"
                                    onClick={() => {
                                      setIdleTtl(opt.seconds);
                                      setOpenPopover(null);
                                    }}
                                    className={`w-full rounded-xl px-3 py-2 text-left transition-colors cursor-pointer ${
                                      idleTtl === opt.seconds
                                        ? 'bg-brand-soft text-brand'
                                        : 'hover:bg-subtle text-ink'
                                    }`}
                                  >
                                    <div className="text-sm font-semibold">{opt.en}</div>
                                    <div className="text-xs text-muted">{opt.hintEn}</div>
                                  </button>
                                ))}
                              </div>
                            )}
                          </span>
                          <span>idle,</span>
                        </>
                      ) : (
                        <>
                          <span
                            data-testid="ep-daily-burn-estimate"
                            className="inline-flex items-center rounded-xl border border-warn/30 bg-warn-soft/50 px-2.5 py-0.5 font-mono text-[15px] font-semibold text-ink"
                          >
                            {accelerator} {formatEstDailyCu(accelerator, locale)}
                          </span>
                          <span>,</span>
                        </>
                      )}
                    </div>

                    <div className="flex flex-wrap items-center gap-x-2.5 gap-y-2">
                      <span>capped at</span>
                      <span className="relative inline-flex" data-ep-popover-anchor>
                        <button
                          type="button"
                          data-testid="token-cu"
                          onClick={() => {
                            setCustomCuInput(String(maxDailyCu));
                            setOpenPopover((p) => (p === 'cu' ? null : 'cu'));
                          }}
                          className={brandTokenCls}
                        >
                          <span className="font-mono tabular">
                            {Number.isInteger(maxDailyCu) ? maxDailyCu : maxDailyCu.toFixed(1)} CU
                          </span>
                          <CaretDown className="h-3.5 w-3.5 opacity-75" weight="bold" />
                        </button>
                        {openPopover === 'cu' && (
                          <div className="absolute left-0 top-[calc(100%+8px)] z-40 w-[264px] rounded-2xl border border-hairline bg-elevated p-2 shadow-popover animate-panel">
                            {DAILY_CU_OPTIONS.map((opt) => (
                              <button
                                key={opt.value}
                                type="button"
                                onClick={() => {
                                  setMaxDailyCu(opt.value);
                                  setOpenPopover(null);
                                }}
                                className={`w-full rounded-xl px-3 py-2 text-left transition-colors cursor-pointer ${
                                  maxDailyCu === opt.value
                                    ? 'bg-brand-soft text-brand'
                                    : 'hover:bg-subtle text-ink'
                                }`}
                              >
                                <div className="font-mono text-sm font-semibold">{opt.en}</div>
                                <div className="text-xs text-muted">{opt.hintEn}</div>
                              </button>
                            ))}
                            <div className="mt-1.5 flex items-center gap-1.5 border-t border-hairline px-2 pt-2">
                              <input
                                type="number"
                                min={0.5}
                                max={500}
                                step={0.5}
                                value={customCuInput}
                                onChange={(e) => setCustomCuInput(e.target.value)}
                                placeholder="Custom CU"
                                className="h-8 w-full rounded-lg border border-hairline bg-canvas px-2.5 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                              />
                              <Button
                                size="sm"
                                variant="secondary"
                                onClick={() => {
                                  const n = Number(customCuInput);
                                  if (Number.isFinite(n) && n >= 0.5 && n <= 500) {
                                    setMaxDailyCu(n);
                                    setOpenPopover(null);
                                  }
                                }}
                              >
                                Apply
                              </Button>
                            </div>
                          </div>
                        )}
                      </span>
                      <span>per day.</span>
                    </div>
                  </div>
                )}
              </div>

              {/* Footer Estimate Line + Advanced Toggle + Primary CTA */}
              <div className="border-t border-hairline px-6 py-4 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-4">
                  <div className="space-y-1.5 min-w-0">
                    <div className="flex flex-wrap items-center gap-2 text-[13px] text-secondary">
                      <span className="h-2 w-2 rounded-full bg-ok shrink-0" />
                      <span>
                        {locale === 'zh'
                          ? lifecycleMode === 'always_on'
                            ? `常驻模式 · ${formatHoursForCu(maxDailyCu, accelerator, locale)} · 达到日上限自动休眠暂停（不跨天自动复启） · NVIDIA ${accelerator} · ${
                                isLlamaCpp
                                  ? selectedModelFile
                                    ? formatShortFileName(selectedModelFile)
                                    : 'GGUF'
                                  : quantization
                              }`
                            : `预计唤醒耗时 ~${estWake} 秒 · 唤醒后约 ${formatEst15MinCu(accelerator)} · 自动匹配 NVIDIA ${accelerator} · ${
                                isLlamaCpp
                                  ? selectedModelFile
                                    ? formatShortFileName(selectedModelFile)
                                    : 'GGUF'
                                  : quantization
                              }`
                          : lifecycleMode === 'always_on'
                            ? `Always-On · ${formatHoursForCu(maxDailyCu, accelerator, locale)} · pauses on daily cap · NVIDIA ${accelerator} · ${
                                isLlamaCpp
                                  ? selectedModelFile
                                    ? formatShortFileName(selectedModelFile)
                                    : 'GGUF'
                                  : quantization
                              }`
                            : `Est. cold wake ~${estWake}s · ${formatEst15MinCu(accelerator)} · NVIDIA ${accelerator} · ${
                                isLlamaCpp
                                  ? selectedModelFile
                                    ? formatShortFileName(selectedModelFile)
                                    : 'GGUF'
                                  : quantization
                              }`}
                      </span>
                      <Badge tone="brand">{effectiveEngine}</Badge>
                    </div>

                    <div className="flex flex-wrap items-center gap-3">
                      <button
                        type="button"
                        data-testid="toggle-advanced-engine"
                        onClick={() => setAdvancedOpen((o) => !o)}
                        className="inline-flex items-center gap-1.5 text-[13px] text-muted hover:text-ink transition-colors cursor-pointer"
                      >
                        <span>
                          {locale === 'zh'
                            ? '查看/微调高级引擎参数'
                            : 'Inspect / tune engine & custom model'}
                        </span>
                        <CaretDown
                          className={`h-3.5 w-3.5 transition-transform ${
                            advancedOpen ? 'rotate-180' : ''
                          }`}
                        />
                      </button>

                      {!activeAcc && (
                        <span className="inline-flex items-center gap-1 text-xs font-medium text-warn">
                          <WarningCircle className="h-3.5 w-3.5" />
                          {accounts.length > 0
                            ? locale === 'zh'
                              ? '当前已接入平台仅支持批处理（如 Kaggle），请再接入 Colab / 优云智算 / AutoDL / Modal / RunPod'
                              : 'Connected platforms are batch-only (e.g. Kaggle); add Colab, CompShare, AutoDL, Modal, or RunPod'
                            : locale === 'zh'
                              ? '尚未接入算力平台（请先在左侧「算力平台」页添加）'
                              : 'No compute platform connected yet'}
                        </span>
                      )}
                      {!hasAdminScope && (
                        <span className="inline-flex items-center gap-1 text-xs font-medium text-warn">
                          <WarningCircle className="h-3.5 w-3.5" />
                          {locale === 'zh'
                            ? '需 endpoints:manage 或 admin 权限'
                            : 'Requires endpoints:manage or admin scope'}
                        </span>
                      )}
                    </div>
                  </div>

                  <Button
                    variant="primary"
                    data-testid="ep-create-submit"
                    disabled={
                      creating ||
                      preflightLoading ||
                      !hasAdminScope ||
                      !activeAcc ||
                      !sanitizeSlug(epId) ||
                      slugAlreadyExists ||
                      !modelName.trim() ||
                      preflight?.status === 'incompatible' ||
                      (preflight?.blockers.length ?? 0) > 0 ||
                      ((preflight?.risks?.length ?? 0) > 0 && !allowRiskyDeploy)
                    }
                    onClick={() => void handleCreate()}
                    className="h-11 px-6 text-sm"
                  >
                    <span>
                      {creating
                        ? locale === 'zh'
                          ? '正在创建端点…'
                          : 'Creating…'
                        : locale === 'zh'
                          ? '创建并进入在线试跑'
                          : 'Create & Open Live Test'}
                    </span>
                    <ArrowRight className="h-4 w-4" />
                  </Button>
                </div>

                {/* Collapsible Advanced Engine & Custom HF Model Panel */}
                {advancedOpen && (
                  <div
                    className="rounded-xl border border-hairline bg-canvas p-4 space-y-3.5 animate-panel"
                    data-testid="advanced-engine-panel"
                  >
                    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
                      <label className="block space-y-1 sm:col-span-2 lg:col-span-2">
                        <span className="text-[13px] font-medium text-secondary">
                          {locale === 'zh'
                            ? '自定义 Hugging Face 模型 ID（可覆盖预设）'
                            : 'Custom Hugging Face Model ID'}
                        </span>
                        <input
                          type="text"
                          data-testid="advanced-hf-model-input"
                          value={modelName}
                          onChange={(e) => setModelName(e.target.value)}
                          placeholder="org/model-name"
                          className="h-9 w-full rounded-xl border border-hairline bg-surface px-3 font-mono text-[13px] text-ink focus:border-brand focus:outline-none transition-colors"
                        />
                      </label>

                      <label className="block space-y-1">
                        <span className="text-[13px] font-medium text-secondary">
                          {locale === 'zh' ? '绑定算力账号' : 'Compute Account'}
                        </span>
                        <div className="relative">
                          <select
                            value={activeAcc}
                            onChange={(e) => setAccountId(e.target.value)}
                            className="h-9 w-full appearance-none rounded-xl border border-hairline bg-surface pl-3 pr-7 font-mono text-[13px] text-ink focus:border-brand focus:outline-none cursor-pointer"
                          >
                            {accounts.length === 0 ? (
                              <option value="">
                                {locale === 'zh' ? '请先接入算力平台' : 'No platforms'}
                              </option>
                            ) : (
                              accounts.map((a) => {
                                const supported = providerSupportsEndpoints(a.provider, providers);
                                return (
                                  <option key={a.id} value={a.id} disabled={!supported}>
                                    {a.id} ({a.provider}
                                    {!supported
                                      ? locale === 'zh'
                                        ? ' · 仅批处理，不支持端点'
                                        : ' · batch only'
                                      : ''}
                                    )
                                  </option>
                                );
                              })
                            )}
                          </select>
                          <CaretDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                        </div>
                      </label>
                    </div>

                    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
                      <label className="block space-y-1">
                        <span className="text-[13px] font-medium text-secondary">
                          {locale === 'zh' ? '显示名称' : 'Display Name'}
                        </span>
                        <input
                          type="text"
                          value={epName}
                          onChange={(e) => setEpName(e.target.value)}
                          className="h-9 w-full rounded-xl border border-hairline bg-surface px-3 text-[13px] text-ink focus:border-brand focus:outline-none"
                        />
                      </label>

                      <label className="block space-y-1">
                        <span className="text-[13px] font-medium text-secondary">
                          {locale === 'zh' ? '显卡类型 (GPU)' : 'Accelerator'}
                        </span>
                        <div className="relative">
                          <select
                            value={accelerator}
                            onChange={(e) => setAccelerator(e.target.value)}
                            className="h-9 w-full appearance-none rounded-xl border border-hairline bg-surface pl-3 pr-7 font-mono text-[13px] text-ink focus:border-brand focus:outline-none cursor-pointer"
                          >
                            {providerAccelerators.map((g) => (
                              <option key={g} value={g}>
                                {g}
                              </option>
                            ))}
                          </select>
                          <CaretDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                        </div>
                      </label>

                      <label className="block space-y-1">
                        <span className="text-[13px] font-medium text-secondary">
                          {locale === 'zh' ? '推理引擎' : 'Inference Engine'}
                        </span>
                        <div className="relative">
                          <select
                            data-testid="advanced-engine-select"
                            value={engine}
                            onChange={(e) => setEngine(e.target.value as EngineKind)}
                            className="h-9 w-full appearance-none rounded-xl border border-hairline bg-surface pl-3 pr-7 font-mono text-[13px] text-ink focus:border-brand focus:outline-none cursor-pointer"
                          >
                            <option value="auto">{formatEngineLabel('auto', locale)}</option>
                            <option value="llamacpp">{formatEngineLabel('llamacpp', locale)}</option>
                            <option value="vllm">{formatEngineLabel('vllm', locale)}</option>
                            <option value="strata">strata</option>
                            <option value="magnitude">magnitude</option>
                          </select>
                          <CaretDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                        </div>
                      </label>

                      <label className="block space-y-1">
                        <span className="text-[13px] font-medium text-secondary">
                          {isLlamaCpp
                            ? locale === 'zh'
                              ? '单槽位上下文 (max_model_len)'
                              : 'Per-Slot Context'
                            : locale === 'zh'
                              ? '上下文长度 (max_model_len)'
                              : 'Max Context Length'}
                        </span>
                        <input
                          type="number"
                          min={512}
                          max={131072}
                          step={512}
                          data-testid="advanced-max-model-len-input"
                          value={maxModelLen ?? ''}
                          onChange={(e) => {
                            const raw = e.target.value.trim();
                            if (!raw) {
                              userPickedMaxLenRef.current = false;
                              setMaxModelLen(null);
                            } else {
                              const n = Number(raw);
                              if (Number.isFinite(n)) {
                                userPickedMaxLenRef.current = true;
                                setMaxModelLen(Math.trunc(n));
                              }
                            }
                          }}
                          placeholder={
                            preflight?.recommended_max_model_len
                              ? String(preflight.recommended_max_model_len)
                              : 'auto (e.g. 4096)'
                          }
                          className="h-9 w-full rounded-xl border border-hairline bg-surface px-3 font-mono text-[13px] text-ink focus:border-brand focus:outline-none"
                        />
                      </label>

                      {!isLlamaCpp ? (
                        <label className="block space-y-1">
                          <span className="text-[13px] font-medium text-secondary">
                            {locale === 'zh' ? 'vLLM 精度 / 量化' : 'vLLM Quantization'}
                          </span>
                          <div className="relative">
                            <select
                              data-testid="advanced-vllm-quant-select"
                              value={quantization}
                              onChange={(e) => {
                                userPickedQuantRef.current = true;
                                setQuantization(e.target.value);
                              }}
                              className="h-9 w-full appearance-none rounded-xl border border-hairline bg-surface pl-3 pr-7 font-mono text-[13px] text-ink focus:border-brand focus:outline-none cursor-pointer"
                            >
                              {['auto', 'fp16', 'bf16', 'awq', 'gptq', 'fp8'].map((q) => (
                                <option key={q} value={q}>
                                  {q}
                                </option>
                              ))}
                            </select>
                            <CaretDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                          </div>
                        </label>
                      ) : (
                        <label className="block space-y-1">
                          <span className="text-[13px] font-medium text-secondary">
                            {locale === 'zh' ? '仓库 Revision 固定' : 'Pinned Revision'}
                          </span>
                          <input
                            type="text"
                            data-testid="advanced-model-revision-input"
                            value={modelRevision}
                            onChange={(e) => setModelRevision(e.target.value)}
                            placeholder={
                              preflight?.detected_revision
                                ? preflight.detected_revision.slice(0, 12)
                                : 'main / commit sha'
                            }
                            className="h-9 w-full rounded-xl border border-hairline bg-surface px-3 font-mono text-[13px] text-ink focus:border-brand focus:outline-none"
                          />
                        </label>
                      )}
                    </div>

                    {/* Single-Account GPU Preemption Fallback Ladder & Hunting Config */}
                    <div className="rounded-xl border border-hairline bg-surface/80 p-3 space-y-2.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-ink">
                          {locale === 'zh'
                            ? '多档显卡回退抢占 & 后台蹲卡（单账号）'
                            : 'Multi-Tier GPU Fallback & Background Hunting'}
                        </span>
                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => {
                              setAccelerator('L4');
                              setFallbackTiers([
                                { accelerator: 'L4', high_mem: false },
                                { accelerator: 'A100', high_mem: true },
                                { accelerator: 'T4', high_mem: false },
                              ]);
                              setHuntEnabled(true);
                            }}
                            className="rounded-lg border border-brand-border bg-brand-soft/60 px-2 py-0.5 text-[11px] font-medium text-brand hover:bg-brand-soft cursor-pointer"
                          >
                            {locale === 'zh'
                              ? '一键套用 L4 → A100(HM) → T4'
                              : 'Apply L4 → A100(HM) → T4'}
                          </button>
                          <label className="inline-flex items-center gap-1.5 text-xs text-secondary cursor-pointer">
                            <input
                              type="checkbox"
                              checked={huntEnabled}
                              onChange={(e) => setHuntEnabled(e.target.checked)}
                              className="rounded border-hairline accent-brand"
                            />
                            {locale === 'zh' ? '缺卡自动后台蹲卡' : 'Enable Hunting'}
                          </label>
                        </div>
                      </div>
                      <div className="flex flex-wrap items-center gap-1.5">
                        {fallbackTiers.map((tier, idx) => (
                          <span
                            key={`${tier.accelerator}-${idx}`}
                            className="inline-flex items-center gap-1.5 rounded-lg border border-hairline bg-canvas px-2 py-1 font-mono text-xs text-ink"
                          >
                            <span>
                              #{idx + 1} {tier.accelerator}
                            </span>
                            <button
                              type="button"
                              onClick={() =>
                                setFallbackTiers((prev) =>
                                  prev.map((item, i) =>
                                    i === idx ? { ...item, high_mem: !item.high_mem } : item
                                  )
                                )
                              }
                              className={`rounded px-1 text-[10px] cursor-pointer ${
                                tier.high_mem
                                  ? 'bg-brand text-white'
                                  : 'bg-subtle text-muted hover:text-ink'
                              }`}
                            >
                              HM
                            </button>
                            <button
                              type="button"
                              onClick={() =>
                                setFallbackTiers((prev) => prev.filter((_, i) => i !== idx))
                              }
                              className="text-muted hover:text-danger cursor-pointer"
                            >
                              ×
                            </button>
                          </span>
                        ))}
                        {(['L4', 'A100', 'T4', 'G4'] as const).map((gpu) => (
                          <button
                            key={gpu}
                            type="button"
                            onClick={() =>
                              setFallbackTiers((prev) =>
                                prev.length >= 6
                                  ? prev
                                  : [...prev, { accelerator: gpu, high_mem: gpu === 'A100' }]
                              )
                            }
                            className="rounded-lg border border-dashed border-hairline px-2 py-1 font-mono text-[11px] text-muted hover:border-brand hover:text-brand cursor-pointer"
                          >
                            + {gpu}
                          </button>
                        ))}
                      </div>
                      {huntEnabled && (
                        <div className="flex flex-wrap items-center gap-3 text-xs text-muted">
                          <label className="inline-flex items-center gap-1.5">
                            <span>
                              {locale === 'zh' ? '最长蹲卡（秒）' : 'Max Hunt (s)'}
                            </span>
                            <input
                              type="number"
                              min={60}
                              max={14400}
                              step={60}
                              value={huntMaxSeconds}
                              onChange={(e) =>
                                setHuntMaxSeconds(Math.max(60, Number(e.target.value) || 1800))
                              }
                              className="h-7 w-24 rounded-lg border border-hairline bg-canvas px-2 font-mono text-xs text-ink"
                            />
                          </label>
                          <span>
                            {locale === 'zh'
                              ? '防风控间隔：切档 5s · 轮次退避 60s/120s/180s · 蹲卡期间 0 CU'
                              : 'Anti-abuse: 5s tier cooldown · 60/120/180s backoff · 0 CU while hunting'}
                          </span>
                        </div>
                      )}
                    </div>

                    {/* Engine-specific llama.cpp GGUF parameters (never leaks vLLM quant here) */}
                    {isLlamaCpp ? (
                      <div
                        data-testid="advanced-llamacpp-params"
                        className="rounded-xl border border-brand-border/40 bg-surface/80 p-3 space-y-3"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                          <span className="font-semibold text-brand">
                            {locale === 'zh'
                              ? 'llama.cpp (GGUF CUDA) 专属推理参数'
                              : 'llama.cpp (GGUF CUDA) Engine Parameters'}
                          </span>
                          <span className="font-mono text-[11px] text-muted">
                            {locale === 'zh'
                              ? '总 KV 缓冲 = 单槽位上下文 × 并发槽位数'
                              : 'Total KV budget = per-slot ctx × parallel slots'}
                          </span>
                        </div>

                        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
                          <label className="block space-y-1 sm:col-span-2 lg:col-span-2">
                            <span className="text-xs font-medium text-secondary">
                              {locale === 'zh'
                                ? 'GGUF 权重文件 (model_file)'
                                : 'GGUF Weight File (model_file)'}
                            </span>
                            {preflight?.gguf_variants && preflight.gguf_variants.length > 0 ? (
                              <div className="relative">
                                <select
                                  data-testid="advanced-gguf-file-select"
                                  value={selectedModelFile ?? ''}
                                  onChange={(e) => {
                                    const v = e.target.value || null;
                                    userPickedFileRef.current = Boolean(v);
                                    setModelFile(v);
                                    setActiveT4Tier(null);
                                  }}
                                  className="h-9 w-full appearance-none rounded-xl border border-hairline bg-canvas pl-3 pr-7 font-mono text-xs text-ink focus:border-brand focus:outline-none cursor-pointer"
                                >
                                  {preflight.gguf_variants.map((v) => (
                                    <option
                                      key={v.model_file}
                                      value={v.model_file}
                                      disabled={!v.shards_complete}
                                    >
                                      {v.quant_type} — {v.model_file} ({v.size_gb.toFixed(2)} GiB)
                                    </option>
                                  ))}
                                </select>
                                <CaretDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                              </div>
                            ) : (
                              <input
                                type="text"
                                data-testid="advanced-gguf-file-input"
                                value={modelFile ?? ''}
                                onChange={(e) => {
                                  const v = e.target.value.trim() || null;
                                  userPickedFileRef.current = Boolean(v);
                                  setModelFile(v);
                                }}
                                placeholder="e.g. Hy-MT3-7B-Q4_K_M.gguf"
                                className="h-9 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                              />
                            )}
                          </label>

                          <label className="block space-y-1">
                            <span className="text-xs font-medium text-secondary">
                              {locale === 'zh'
                                ? 'GPU 卸载层数 (-ngl，-1=全部)'
                                : 'GPU Offload Layers (-1=All)'}
                            </span>
                            <input
                              type="number"
                              min={-1}
                              max={256}
                              step={1}
                              data-testid="advanced-llamacpp-ngl"
                              value={nGpuLayers}
                              onChange={(e) => {
                                llamaParamsTouchedRef.current = true;
                                const n = Number(e.target.value);
                                if (Number.isFinite(n)) setNGpuLayers(Math.trunc(n));
                              }}
                              className="h-9 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                            />
                          </label>
                        </div>

                        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-5 gap-3">
                          <label className="block space-y-1">
                            <span className="text-xs font-medium text-secondary">
                              {locale === 'zh' ? '并发槽位 (--parallel)' : 'Parallel Slots'}
                            </span>
                            <input
                              type="number"
                              min={1}
                              max={16}
                              step={1}
                              data-testid="advanced-llamacpp-slots"
                              value={parallelSlots}
                              onChange={(e) => {
                                llamaParamsTouchedRef.current = true;
                                const n = Number(e.target.value);
                                if (Number.isFinite(n) && n >= 1) setParallelSlots(Math.trunc(n));
                              }}
                              className="h-9 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                            />
                          </label>

                          <label className="block space-y-1">
                            <span className="text-xs font-medium text-secondary">
                              {locale === 'zh' ? '批处理 (batch_size)' : 'Batch Size'}
                            </span>
                            <input
                              type="number"
                              min={64}
                              max={4096}
                              step={64}
                              value={batchSize}
                              onChange={(e) => {
                                llamaParamsTouchedRef.current = true;
                                const n = Number(e.target.value);
                                if (Number.isFinite(n) && n >= 64) setBatchSize(Math.trunc(n));
                              }}
                              className="h-9 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                            />
                          </label>

                          <label className="block space-y-1">
                            <span className="text-xs font-medium text-secondary">
                              {locale === 'zh' ? '微批 (ubatch_size)' : 'Micro-Batch'}
                            </span>
                            <input
                              type="number"
                              min={32}
                              max={2048}
                              step={32}
                              value={ubatchSize}
                              onChange={(e) => {
                                llamaParamsTouchedRef.current = true;
                                const n = Number(e.target.value);
                                if (Number.isFinite(n) && n >= 32) setUbatchSize(Math.trunc(n));
                              }}
                              className="h-9 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                            />
                          </label>

                          <label className="block space-y-1">
                            <span className="text-xs font-medium text-secondary">
                              {locale === 'zh' ? 'KV Cache 精度' : 'KV Cache Type'}
                            </span>
                            <div className="relative">
                              <select
                                data-testid="advanced-llamacpp-kv-type"
                                value={kvCacheType}
                                onChange={(e) => {
                                  llamaParamsTouchedRef.current = true;
                                  setKvCacheType(e.target.value as KvCacheType);
                                }}
                                className="h-9 w-full appearance-none rounded-xl border border-hairline bg-canvas pl-3 pr-7 font-mono text-xs text-ink focus:border-brand focus:outline-none cursor-pointer"
                              >
                                <option value="f16">f16 (原精度)</option>
                                <option value="q8_0">q8_0 (省 ~50% KV)</option>
                                <option value="q4_0">q4_0 (极限省 KV)</option>
                              </select>
                              <CaretDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                            </div>
                          </label>

                          <label className="flex items-end pb-2 gap-2 cursor-pointer">
                            <input
                              type="checkbox"
                              checked={flashAttn}
                              onChange={(e) => {
                                llamaParamsTouchedRef.current = true;
                                setFlashAttn(e.target.checked);
                              }}
                              className="h-4 w-4 rounded border-hairline accent-brand cursor-pointer"
                            />
                            <span className="text-xs font-medium text-secondary">Flash Attn</span>
                          </label>
                        </div>
                      </div>
                    ) : (
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                        <label className="block space-y-1">
                          <span className="text-xs font-medium text-secondary">
                            {locale === 'zh'
                              ? '仓库 Revision（可选，固定提交哈希保证可复现）'
                              : 'Repository Revision (optional commit SHA)'}
                          </span>
                          <input
                            type="text"
                            value={modelRevision}
                            onChange={(e) => setModelRevision(e.target.value)}
                            placeholder={
                              preflight?.detected_revision
                                ? preflight.detected_revision.slice(0, 12)
                                : 'main'
                            }
                            className="h-9 w-full rounded-xl border border-hairline bg-surface px-3 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                          />
                        </label>
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          </Card>

          {/* Single-line Quick Fill Scenario Strip (4 popular templates) */}
          <div className="flex flex-wrap items-center gap-2 px-1" data-testid="quick-scenario-strip">
            <span className="text-[13px] text-muted mr-1">
              {locale === 'zh' ? '快速填入场景：' : 'Quick fill:'}
            </span>
            {QUICK_SCENARIO_CHIPS.map((chip) => {
              const preset = ALL_ENDPOINT_PRESETS.find((p) => p.id === chip.slug);
              if (!preset) return null;
              const isSelected = modelName === preset.model_name;
              return (
                <button
                  key={chip.slug}
                  type="button"
                  data-quick-scenario={chip.slug}
                  onClick={() => applyPreset(preset)}
                  className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-[13px] transition-all active:scale-[0.98] cursor-pointer ${
                    isSelected
                      ? 'border-brand-border bg-brand-soft text-brand font-medium'
                      : 'border-hairline bg-surface text-secondary hover:border-brand-border hover:bg-brand-soft/40 hover:text-ink'
                  }`}
                >
                  <span className="opacity-85">{locale === 'zh' ? chip.tagZh : chip.tagEn}</span>
                  <span className="font-mono text-xs">{chip.label}</span>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* =====================================================================
          TAB 1B: STEP 2 — IN-PLACE LIVE PLAYGROUND & COPYABLE INTEGRATION CODE
         ===================================================================== */}
      {activeTab === 'create' && activePlaygroundEp && (
        <div className="space-y-4 animate-panel" data-testid="ep-step2-playground">
          {/* Top Summary Strip */}
          <Card className="p-4 sm:p-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-3 min-w-0">
                <ModelBrandLogo
                  logoKey={resolveLogoKeyForModelId(activePlaygroundEp.model_name)}
                  size="md"
                  active={activePlaygroundEp.state === 'warm'}
                />
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-mono text-base font-semibold text-ink">
                      {activePlaygroundEp.id}
                    </span>
                    <Badge tone="brand" mono={false}>
                      {protocolLabel(activePlaygroundEp.capability, locale)}
                    </Badge>
                    <Badge tone={endpointTone(activePlaygroundEp.state)} mono={false}>
                      {formatEndpointState(activePlaygroundEp.state, locale)}
                    </Badge>
                    {activePlaygroundEp.lifecycle_mode === 'always_on' && (
                      <Badge
                        tone={activePlaygroundEp.keep_warm_active ? 'ok' : 'warn'}
                        mono={false}
                      >
                        {activePlaygroundEp.keep_warm_active
                          ? locale === 'zh'
                            ? '常驻保活中'
                            : 'Always-On Active'
                          : formatEndpointPauseReason(activePlaygroundEp.pause_reason, locale) ||
                            (locale === 'zh' ? '常驻已暂停' : 'Always-On Paused')}
                      </Badge>
                    )}
                  </div>
                  <div className="mt-0.5 font-mono text-xs text-muted truncate">
                    {activePlaygroundEp.model_name} · {activePlaygroundEp.accelerator} (
                    {activePlaygroundEp.quantization})
                    {activePlaygroundEp.max_model_len
                      ? ` · ctx ${activePlaygroundEp.max_model_len}`
                      : ''}{' '}
                    ·{' '}
                    {activePlaygroundEp.lifecycle_mode === 'always_on'
                      ? locale === 'zh'
                        ? '常驻保活（免空闲回收）'
                        : 'Always-On keep-alive'
                      : `${formatIdleLabel(activePlaygroundEp.idle_ttl_seconds, locale)} ${locale === 'zh' ? '自动休眠' : 'idle sleep'}`}{' '}
                    · {activePlaygroundEp.daily_estimated_cu.toFixed(2)}/
                    {activePlaygroundEp.max_daily_cu.toFixed(1)} CU
                  </div>
                  {activePlaygroundEp.last_error && (
                    <div className="mt-1.5 flex items-center gap-1.5 text-xs text-danger">
                      <WarningCircle className="h-3.5 w-3.5 shrink-0" />
                      <span className="truncate">{activePlaygroundEp.last_error}</span>
                    </div>
                  )}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {hasAdminScope && (
                  <Button
                    variant="secondary"
                    size="sm"
                    data-testid="ep-playground-edit-btn"
                    onClick={() => openEditModal(activePlaygroundEp)}
                  >
                    <PencilSimple className="h-3.5 w-3.5" />
                    {locale === 'zh' ? '编辑配置' : 'Edit'}
                  </Button>
                )}
                {activePlaygroundEp.state === 'draining' ||
                activePlaygroundEp.state === 'stopping' ? (
                  <Button variant="secondary" size="sm" disabled>
                    <MoonStars className="h-3.5 w-3.5" />
                    {activePlaygroundEp.state === 'draining'
                      ? locale === 'zh'
                        ? '排空释放中…'
                        : 'Draining…'
                      : locale === 'zh'
                        ? '正在释放…'
                        : 'Stopping…'}
                  </Button>
                ) : activePlaygroundEp.state !== 'warm' ? (
                  <Button
                    variant="secondary"
                    size="sm"
                    disabled={
                      isEndpointBusy(activePlaygroundEp.id) ||
                      activePlaygroundEp.state === 'warming'
                    }
                    onClick={() => void handleWake(activePlaygroundEp)}
                  >
                    <Play className="h-3.5 w-3.5 text-brand" />
                    {activePlaygroundEp.lifecycle_mode === 'always_on'
                      ? locale === 'zh'
                        ? '启动 / 恢复常驻'
                        : 'Start / Resume Always-On'
                      : locale === 'zh'
                        ? '手动预热'
                        : 'Wake Now'}
                  </Button>
                ) : (
                  <Button
                    variant="secondary"
                    size="sm"
                    disabled={isEndpointBusy(activePlaygroundEp.id) || !hasAdminScope}
                    onClick={() => void handleSleep(activePlaygroundEp)}
                  >
                    <MoonStars className="h-3.5 w-3.5" />
                    {activePlaygroundEp.lifecycle_mode === 'always_on'
                      ? locale === 'zh'
                        ? '暂停常驻 (0 CU)'
                        : 'Pause Always-On (0 CU)'
                      : locale === 'zh'
                        ? '立即休眠 (0 CU)'
                        : 'Sleep (0 CU)'}
                  </Button>
                )}

                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => {
                    playgroundSeqRef.current += 1;
                    setPlaygroundEpId(null);
                    setTesting(false);
                    setTestOutput(null);
                    setTestError(null);
                  }}
                >
                  <ArrowLeft className="h-3.5 w-3.5" />
                  {locale === 'zh' ? '再建一个端点' : 'Create Another'}
                </Button>
              </div>
            </div>
          </Card>

          {/* Two-Column Stage: Left Live Test | Right Copyable Code */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
            {/* Left: Live Test Console */}
            <Card className="lg:col-span-6 p-5 space-y-4">
              <div className="flex items-center justify-between gap-2 border-b border-hairline pb-3">
                <div className="flex items-center gap-2">
                  <TerminalWindow className="h-4 w-4 text-brand" weight="duotone" />
                  <h2 className="text-[15px] font-semibold text-ink">
                    {locale === 'zh' ? '原地在线试跑' : 'Live Test Request'}
                  </h2>
                </div>
                <span className="font-mono text-xs text-muted">
                  POST /{protocolPath(activePlaygroundEp.capability)}
                </span>
              </div>

              <label className="block space-y-1.5">
                <span className="text-[13px] font-medium text-secondary">
                  {activePlaygroundEp.capability === 'rerank'
                    ? locale === 'zh'
                      ? '检索词 (Query)'
                      : 'Query'
                    : activePlaygroundEp.capability === 'embedding'
                      ? locale === 'zh'
                        ? '待向量化文本 (Input)'
                        : 'Input Text'
                      : locale === 'zh'
                        ? '测试提示词 (Prompt)'
                        : 'Prompt'}
                </span>
                <input
                  type="text"
                  data-testid="playground-input"
                  value={testInput}
                  onChange={(e) => setTestInput(e.target.value)}
                  className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors"
                />
              </label>

              {activePlaygroundEp.capability === 'rerank' && (
                <label className="block space-y-1.5">
                  <span className="text-[13px] font-medium text-secondary">
                    {locale === 'zh' ? '候选文档（每行一条）' : 'Documents (one per line)'}
                  </span>
                  <textarea
                    rows={3}
                    value={testDocs}
                    onChange={(e) => setTestDocs(e.target.value)}
                    className="w-full rounded-xl border border-hairline bg-canvas p-3 font-mono text-[13px] text-ink focus:border-brand focus:bg-surface focus:outline-none"
                  />
                </label>
              )}

              <Button
                variant="primary"
                data-testid="playground-send-btn"
                disabled={
                  testing ||
                  activePlaygroundEp.state === 'draining' ||
                  activePlaygroundEp.state === 'stopping'
                }
                onClick={() => void handleRunPlayground()}
                className="w-full"
              >
                <Play className="h-4 w-4" />
                {activePlaygroundEp.state === 'draining'
                  ? locale === 'zh'
                    ? '端点正在排空释放 GPU，请稍后再试…'
                    : 'Endpoint draining GPU; retry shortly…'
                  : activePlaygroundEp.state === 'stopping'
                    ? locale === 'zh'
                      ? '端点正在停止释放…'
                      : 'Endpoint stopping…'
                    : testing
                      ? locale === 'zh'
                        ? '正在发送请求（如处于休眠将自动拉起）…'
                        : 'Sending (auto-waking if sleeping)…'
                      : locale === 'zh'
                        ? '发一条测试请求'
                        : 'Send Test Request'}
              </Button>

              {testError && (
                <ErrorNotice
                  title={locale === 'zh' ? '调用失败' : 'Request Failed'}
                  message={testError}
                />
              )}

              {testOutput ? (
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs text-ok font-medium">
                    <span className="inline-flex items-center gap-1">
                      <CheckCircle className="h-3.5 w-3.5" weight="fill" />
                      {locale === 'zh' ? 'HTTP 200 · 返回结果' : 'HTTP 200 · Response'}
                    </span>
                  </div>
                  <pre
                    data-testid="playground-output"
                    className="max-h-64 overflow-auto rounded-xl border border-hairline bg-canvas p-3.5 font-mono text-xs leading-relaxed text-ink"
                  >
                    {testOutput}
                  </pre>
                </div>
              ) : (
                <div className="rounded-xl border border-dashed border-hairline bg-canvas px-4 py-6 text-center text-[13px] text-muted">
                  {locale === 'zh'
                    ? '点击上方按钮发起真实调用；首次请求会自动从 0 CU 休眠态唤醒并返回标准 JSON。'
                    : 'Click above to send a real call. Sleeping endpoints wake automatically on first request.'}
                </div>
              )}
            </Card>

            {/* Right: Copyable Integration Code */}
            <Card className="lg:col-span-6 p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline pb-3">
                <div className="flex items-center gap-2">
                  <Code className="h-4 w-4 text-brand" weight="duotone" />
                  <h2 className="text-[15px] font-semibold text-ink">
                    {locale === 'zh' ? '外部项目接入代码' : 'Integration Snippet'}
                  </h2>
                </div>

                <div className="inline-flex items-center gap-1 rounded-xl border border-hairline bg-canvas p-0.5">
                  {(
                    [
                      ...(activePlaygroundEp.capability === 'llm'
                        ? [{ id: 'plugin' as const, label: locale === 'zh' ? '翻译插件' : 'Plugin' }]
                        : []),
                      { id: 'python' as const, label: 'Python' },
                      { id: 'curl' as const, label: 'cURL' },
                      { id: 'ts' as const, label: 'TypeScript' },
                    ]
                  ).map((lang) => (
                    <button
                      key={lang.id}
                      type="button"
                      data-testid={`ep-code-tab-${lang.id}`}
                      onClick={() => setCodeLang(lang.id)}
                      className={`rounded-lg px-2.5 py-1 text-xs font-medium transition-colors cursor-pointer ${
                        codeLang === lang.id
                          ? 'bg-surface text-brand shadow-xs'
                          : 'text-muted hover:text-ink'
                      }`}
                    >
                      {lang.label}
                    </button>
                  ))}
                </div>
              </div>

              {/* OpenAI Base URL + Model ID Copy Bars (for Immersive Translate / Bob / Pot / OpenAI SDK) */}
              <div className="grid grid-cols-1 gap-2">
                <div className="flex items-center justify-between gap-2 rounded-xl border border-brand-border/50 bg-brand-soft/30 px-3 py-2">
                  <div className="min-w-0 flex items-center gap-2 font-mono text-xs text-ink">
                    <span className="font-semibold text-brand shrink-0">Base URL</span>
                    <span className="truncate">
                      {`${origin}/api/v1/endpoints/${activePlaygroundEp.id}`}
                    </span>
                  </div>
                  <Button
                    variant="ghost"
                    size="sm"
                    data-testid="ep-copy-base-url-btn"
                    onClick={() =>
                      copyText(
                        `${origin}/api/v1/endpoints/${activePlaygroundEp.id}`,
                        'baseUrl'
                      )
                    }
                  >
                    {copiedTarget === 'baseUrl' ? (
                      <Check className="h-3.5 w-3.5 text-ok" />
                    ) : (
                      <Copy className="h-3.5 w-3.5" />
                    )}
                    <span>
                      {copiedTarget === 'baseUrl'
                        ? locale === 'zh'
                          ? '已复制'
                          : 'Copied'
                        : locale === 'zh'
                          ? '复制 Base URL'
                          : 'Copy Base URL'}
                    </span>
                  </Button>
                </div>

                <div className="flex items-center justify-between gap-2 rounded-xl border border-hairline bg-canvas px-3 py-2">
                  <div className="min-w-0 flex items-center gap-2 font-mono text-xs text-ink">
                    <span className="font-semibold text-secondary shrink-0">Model</span>
                    <span className="truncate">{activePlaygroundEp.model_name}</span>
                  </div>
                  <Button
                    variant="ghost"
                    size="sm"
                    data-testid="ep-copy-model-id-btn"
                    onClick={() => copyText(activePlaygroundEp.model_name, 'model')}
                  >
                    {copiedTarget === 'model' ? (
                      <Check className="h-3.5 w-3.5 text-ok" />
                    ) : (
                      <Copy className="h-3.5 w-3.5" />
                    )}
                    <span>
                      {copiedTarget === 'model'
                        ? locale === 'zh'
                          ? '已复制'
                          : 'Copied'
                        : locale === 'zh'
                          ? '复制模型名'
                          : 'Copy Model'}
                    </span>
                  </Button>
                </div>

                {/* Endpoint Full POST URL Copy Bar */}
                <div className="flex items-center justify-between gap-2 rounded-xl border border-hairline bg-canvas px-3 py-2">
                  <div className="min-w-0 flex items-center gap-2 font-mono text-xs text-ink">
                    <span className="font-semibold text-brand shrink-0">POST</span>
                    <span className="truncate">
                      {`${origin}/api/v1/endpoints/${activePlaygroundEp.id}/${protocolPath(activePlaygroundEp.capability)}`}
                    </span>
                  </div>
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() =>
                      copyText(
                        `${origin}/api/v1/endpoints/${activePlaygroundEp.id}/${protocolPath(activePlaygroundEp.capability)}`,
                        'url'
                      )
                    }
                  >
                    {copiedTarget === 'url' ? (
                      <Check className="h-3.5 w-3.5 text-ok" />
                    ) : (
                      <Copy className="h-3.5 w-3.5" />
                    )}
                    <span>
                      {copiedTarget === 'url'
                        ? locale === 'zh'
                          ? '已复制'
                          : 'Copied'
                        : locale === 'zh'
                          ? '复制完整路径'
                          : 'Copy Full URL'}
                    </span>
                  </Button>
                </div>
              </div>

              {/* Code Block */}
              <div className="relative">
                <pre className="max-h-72 overflow-auto rounded-xl border border-hairline bg-canvas p-4 font-mono text-xs leading-relaxed text-ink whitespace-pre">
                  {buildIntegrationCode(activePlaygroundEp, codeLang, origin, locale)}
                </pre>
                <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs text-muted">
                    {locale === 'zh'
                      ? '提示：可在左侧「接入集成」签发仅含 endpoints:invoke 作用域的受限密钥。'
                      : 'Tip: Mint a scoped endpoints:invoke key under Integrations.'}
                  </span>
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() =>
                      copyText(
                        buildIntegrationCode(activePlaygroundEp, codeLang, origin, locale),
                        'code'
                      )
                    }
                  >
                    {copiedTarget === 'code' ? (
                      <Check className="h-3.5 w-3.5 text-ok" />
                    ) : (
                      <Copy className="h-3.5 w-3.5" />
                    )}
                    <span>
                      {copiedTarget === 'code'
                        ? locale === 'zh'
                          ? '已复制代码'
                          : 'Copied'
                        : locale === 'zh'
                          ? '复制代码'
                          : 'Copy Code'}
                    </span>
                  </Button>
                </div>
              </div>
            </Card>
          </div>
        </div>
      )}

      {/* =====================================================================
          TAB 2: MY ENDPOINTS LEDGER
         ===================================================================== */}
      {activeTab === 'list' && (
        <div data-testid="ep-list-card" className="animate-panel">
        <Card className="overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline px-5 py-3.5">
            <div className="flex items-center gap-2.5 text-sm">
              <span className="font-semibold text-ink">
                {locale === 'zh'
                  ? `共 ${endpoints.length} 个按需端点`
                  : `${endpoints.length} Configured Endpoints`}
              </span>
              <span className="text-muted">·</span>
              <span className="text-[13px] text-ok font-medium">
                {endpoints.filter((e) => e.state === 'warm').length}{' '}
                {locale === 'zh' ? '个热态运行中' : 'warm'}
              </span>
            </div>
            <Button
              variant="primary"
              size="sm"
              onClick={() => {
                setActiveTab('create');
                setPlaygroundEpId(null);
              }}
            >
              <Plus className="h-3.5 w-3.5" />
              {locale === 'zh' ? '一句话新建端点' : 'New Endpoint'}
            </Button>
          </div>

          {isLoading ? (
            <div className="p-6 space-y-3">
              <div className="h-16 rounded-xl bg-subtle animate-pulse" />
              <div className="h-16 rounded-xl bg-subtle animate-pulse" />
            </div>
          ) : endpoints.length === 0 ? (
            <EmptyState
              icon={<Lightning className="h-5 w-5 text-brand" weight="duotone" />}
              title={locale === 'zh' ? '还没有按需模型端点' : 'No On-Demand Endpoints Yet'}
              description={
                locale === 'zh'
                  ? '用一句话挑好模型与自动休眠规则，创建后平时 0 CU 休眠，外部应用调用时自动拉起。'
                  : 'Configure a model and auto-sleep rule in one sentence. Endpoints sleep at 0 CU when idle.'
              }
              action={
                <Button
                  variant="primary"
                  onClick={() => {
                    setActiveTab('create');
                    setPlaygroundEpId(null);
                  }}
                >
                  <Plus className="h-4 w-4" />
                  {locale === 'zh' ? '一句话新建第一个端点' : 'Create First Endpoint'}
                </Button>
              }
            />
          ) : (
            <>
              <div className="divide-y divide-hairline">
                {endpointsPagination.pageItems.map((ep) => {
                  const pct =
                    ep.max_daily_cu > 0
                      ? Math.min(100, (ep.daily_estimated_cu / ep.max_daily_cu) * 100)
                      : 0;
                  return (
                    <div
                      key={ep.id}
                      data-endpoint-row={ep.id}
                      className="px-5 py-4 flex flex-wrap items-center justify-between gap-4 hover:bg-canvas/60 transition-colors"
                    >
                      <div className="flex items-center gap-3 min-w-0 flex-1">
                        <ModelBrandLogo
                          logoKey={resolveLogoKeyForModelId(ep.model_name)}
                          size="md"
                          active={ep.state === 'warm'}
                        />
                        <div className="min-w-0 space-y-1 flex-1">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="font-mono text-sm font-semibold text-ink">
                              {ep.id}
                            </span>
                            <Badge tone="brand" mono={false}>
                              {protocolLabel(ep.capability, locale)}
                            </Badge>
                            {ep.engine && ep.engine !== 'auto' && (
                              <Badge tone="neutral">{ep.engine}</Badge>
                            )}
                            <Badge tone={endpointTone(ep.state)} mono={false}>
                              {formatEndpointState(ep.state, locale)}
                            </Badge>
                            {ep.lifecycle_mode === 'always_on' && (
                              <Badge
                                tone={ep.keep_warm_active ? 'ok' : 'warn'}
                                mono={false}
                              >
                                {ep.keep_warm_active
                                  ? (ep.rewake_attempts ?? 0) > 0 && ep.state !== 'warm'
                                    ? locale === 'zh'
                                      ? `常驻自愈重试 (${ep.rewake_attempts ?? 0}/3)`
                                      : `Self-healing (${ep.rewake_attempts ?? 0}/3)`
                                    : locale === 'zh'
                                      ? '常驻保活'
                                      : 'Always-On'
                                  : formatEndpointPauseReason(ep.pause_reason, locale) ||
                                    (locale === 'zh' ? '常驻已暂停' : 'Paused')}
                              </Badge>
                            )}
                            {ep.health_failures > 0 && (
                              <Badge tone="danger" mono={false}>
                                {locale === 'zh'
                                  ? `失败 ${ep.health_failures} 次`
                                  : `${ep.health_failures} failures`}
                              </Badge>
                            )}
                          </div>
                          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-xs text-muted">
                            <span className="truncate max-w-[320px]">
                              {ep.model_name}
                              {ep.model_file ? ` / ${formatShortFileName(ep.model_file)}` : ''}
                            </span>
                            <span>
                              {ep.active_accelerator && ep.active_accelerator !== ep.accelerator
                                ? `${ep.accelerator} → ${ep.active_accelerator}${ep.active_high_mem ? '(HM)' : ''}`
                                : `${ep.active_accelerator || ep.accelerator}${ep.active_high_mem ? '(HM)' : ''}`}{' '}
                              ·{' '}
                              {ep.engine === 'llamacpp'
                                ? `llamacpp${
                                    ep.engine_config &&
                                    typeof (ep.engine_config as LlamaCppEngineConfig).kv_cache_type ===
                                      'string'
                                      ? ` · kv:${(ep.engine_config as LlamaCppEngineConfig).kv_cache_type}`
                                      : ''
                                  }`
                                : ep.engine === 'comfyui'
                                  ? 'comfyui'
                                  : ep.quantization}
                              {ep.max_model_len ? ` · ctx ${ep.max_model_len}` : ''}
                            </span>
                            <span>
                              {ep.lifecycle_mode === 'always_on'
                                ? locale === 'zh'
                                  ? '常驻保活（无空闲回收）'
                                  : 'Always-On keep-alive'
                                : locale === 'zh'
                                  ? `空闲 ${formatIdleLabel(ep.idle_ttl_seconds, locale)} 休眠`
                                  : `TTL ${formatIdleLabel(ep.idle_ttl_seconds, locale)}`}
                            </span>
                            <span className="inline-flex items-center gap-2 tabular">
                              <span>
                                {ep.daily_estimated_cu.toFixed(2)} / {ep.max_daily_cu.toFixed(1)} CU
                              </span>
                              <span className="hidden sm:inline-block h-1.5 w-16 overflow-hidden rounded-full bg-subtle">
                                <span
                                  className={`block h-full rounded-full ${
                                    pct >= 85 ? 'bg-danger' : 'bg-brand'
                                  }`}
                                  style={{ width: `${Math.max(pct, pct > 0 ? 6 : 0)}%` }}
                                />
                              </span>
                            </span>
                          </div>
                          {ep.state === 'hunting' && ep.hunting_status_detail && (
                            <div className="flex items-center gap-1.5 text-xs text-warn font-mono">
                              <span className="truncate">
                                {ep.hunting_status_detail}
                                {ep.hunting_attempts ? ` (#${ep.hunting_attempts})` : ''}
                              </span>
                            </div>
                          )}
                          {ep.last_error && (
                            <div
                              data-testid={`ep-last-error-${ep.id}`}
                              className="flex items-center gap-1.5 text-xs text-danger"
                            >
                              <WarningCircle className="h-3.5 w-3.5 shrink-0" />
                              <span className="truncate">{ep.last_error}</span>
                            </div>
                          )}
                        </div>
                      </div>

                      <div className="flex items-center gap-2 shrink-0">
                        <Button
                          variant="secondary"
                          size="sm"
                          onClick={() => openPlaygroundFor(ep)}
                        >
                          <TerminalWindow className="h-3.5 w-3.5 text-brand" />
                          {locale === 'zh' ? '试跑 & 代码' : 'Test & Code'}
                        </Button>

                        {hasAdminScope && (
                          <Button
                            variant="secondary"
                            size="sm"
                            data-testid={`ep-edit-btn-${ep.id}`}
                            onClick={() => openEditModal(ep)}
                          >
                            <PencilSimple className="h-3.5 w-3.5" />
                            {locale === 'zh' ? '编辑' : 'Edit'}
                          </Button>
                        )}

                        {ep.state !== 'warm' &&
                        ep.state !== 'draining' &&
                        ep.state !== 'hunting' ? (
                          <Button
                            variant="secondary"
                            size="sm"
                            data-testid={
                              ep.lifecycle_mode === 'always_on'
                                ? `ep-resume-btn-${ep.id}`
                                : `ep-wake-btn-${ep.id}`
                            }
                            disabled={
                              isEndpointBusy(ep.id) ||
                              ep.state === 'stopping' ||
                              ep.state === 'warming'
                            }
                            onClick={() => void handleWake(ep)}
                          >
                            <Play className="h-3.5 w-3.5 text-brand" />
                            {ep.hunting_config?.enabled
                              ? locale === 'zh'
                                ? '抢卡启动'
                                : 'Hunt GPU'
                              : ep.lifecycle_mode === 'always_on'
                                ? locale === 'zh'
                                  ? '启动 / 恢复'
                                  : 'Resume'
                                : locale === 'zh'
                                  ? '预热'
                                  : 'Wake'}
                          </Button>
                        ) : (
                          <Button
                            variant="secondary"
                            size="sm"
                            data-testid={
                              ep.state === 'hunting'
                                ? `ep-cancel-hunt-btn-${ep.id}`
                                : ep.lifecycle_mode === 'always_on'
                                  ? `ep-pause-btn-${ep.id}`
                                  : `ep-sleep-btn-${ep.id}`
                            }
                            disabled={
                              isEndpointBusy(ep.id) || !hasAdminScope || ep.state === 'draining'
                            }
                            onClick={() => void handleSleep(ep)}
                          >
                            <MoonStars className="h-3.5 w-3.5" />
                            {ep.state === 'hunting'
                              ? locale === 'zh'
                                ? '取消蹲卡'
                                : 'Cancel Hunt'
                              : ep.state === 'draining'
                                ? locale === 'zh'
                                  ? '排空中…'
                                  : 'Draining…'
                                : ep.lifecycle_mode === 'always_on'
                                  ? locale === 'zh'
                                    ? '暂停常驻'
                                    : 'Pause'
                                  : locale === 'zh'
                                    ? '休眠释放'
                                    : 'Sleep'}
                          </Button>
                        )}

                        {hasAdminScope &&
                          (confirmDeleteId === ep.id ? (
                            <div className="inline-flex items-center gap-1 rounded-lg border border-danger-border bg-danger-soft/50 px-1.5 py-0.5">
                              <Button
                                variant="danger"
                                size="sm"
                                disabled={isEndpointBusy(ep.id)}
                                onClick={() => void handleDelete(ep)}
                              >
                                {locale === 'zh' ? '确认删除' : 'Confirm'}
                              </Button>
                              <Button
                                variant="ghost"
                                size="sm"
                                disabled={isEndpointBusy(ep.id)}
                                onClick={() => setConfirmDeleteId(null)}
                              >
                                {locale === 'zh' ? '取消' : 'Cancel'}
                              </Button>
                            </div>
                          ) : (
                            <Button
                              variant="ghost"
                              size="sm"
                              disabled={isEndpointBusy(ep.id)}
                              onClick={() => setConfirmDeleteId(ep.id)}
                              aria-label={`Delete ${ep.id}`}
                            >
                              <Trash className="h-3.5 w-3.5 text-danger" />
                            </Button>
                          ))}
                      </div>
                    </div>
                  );
                })}
              </div>

              <Pagination
                page={endpointsPagination.page}
                pageSize={endpointsPagination.pageSize}
                totalItems={endpointsPagination.totalItems}
                onPageChange={endpointsPagination.setPage}
                onPageSizeChange={endpointsPagination.setPageSize}
                pageSizeOptions={endpointsPagination.pageSizeOptions}
                locale={locale}
                variant="footer"
                testId="pagination-endpoints"
              />
            </>
          )}
        </Card>
        </div>
      )}

      {/* =====================================================================
          CENTERED 35-MODEL PICKER MODAL (Portaled to document.body for true viewport backdrop)
         ===================================================================== */}
      {modelModalOpen &&
        typeof document !== 'undefined' &&
        createPortal(
          <div
            className="fixed inset-0 z-50 flex items-center justify-center bg-ink/30 p-4 backdrop-blur-xs"
            role="dialog"
            aria-modal="true"
            aria-label={locale === 'zh' ? '选择按需端点模型' : 'Choose Endpoint Model'}
            onMouseDown={(e) => {
              if (e.target === e.currentTarget) setModelModalOpen(false);
            }}
            data-testid="ep-model-picker-modal"
          >
            <div className="flex max-h-[84vh] w-full max-w-[740px] flex-col overflow-hidden rounded-2xl border border-hairline bg-surface shadow-popover animate-panel">
            {/* Modal Header */}
            <div className="flex items-center justify-between gap-3 border-b border-hairline px-5 py-4">
              <div>
                <h2 className="text-base font-semibold text-ink">
                  {locale === 'zh'
                    ? `T4 已验证精选模型（${ALL_ENDPOINT_PRESETS.length} 款实测通过）`
                    : `Verified T4 Preset Models (${ALL_ENDPOINT_PRESETS.length} Live-Checked)`}
                </h2>
                <p className="text-xs text-muted mt-0.5">
                  {locale === 'zh'
                    ? '以下模型均已通过 Hugging Face 配置与 T4 15 GiB 显存核验；也可直接在顶部输入框粘贴任意公开 HF 模型 ID'
                    : 'All presets are verified against Hugging Face configs and Colab T4 15 GiB VRAM; or type any public HF model ID directly'}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setModelModalOpen(false)}
                aria-label={locale === 'zh' ? '关闭弹窗' : 'Close dialog'}
                className="flex h-8 w-8 items-center justify-center rounded-lg text-muted hover:bg-subtle hover:text-ink transition-colors cursor-pointer"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {/* Search + Category & GPU Filters */}
            <div className="space-y-2.5 border-b border-hairline bg-canvas/70 px-5 py-3">
              <div className="relative">
                <MagnifyingGlass className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted" />
                <input
                  ref={modalSearchRef}
                  type="text"
                  data-testid="ep-modal-search"
                  value={presetSearch}
                  onChange={(e) => setPresetSearch(e.target.value)}
                  placeholder={
                    locale === 'zh'
                      ? '搜索模型名称、厂商或用途（如 Qwen、翻译、向量）…'
                      : 'Search model, vendor, or use case…'
                  }
                  className="h-9 w-full rounded-xl border border-hairline bg-surface pl-9 pr-8 text-sm text-ink placeholder:text-muted focus:border-brand focus:outline-none"
                />
                {presetSearch && (
                  <button
                    type="button"
                    onClick={() => setPresetSearch('')}
                    className="absolute right-2.5 top-1/2 -translate-y-1/2 text-muted hover:text-ink cursor-pointer"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-1">
                  {(
                    [
                      { id: 'all', zh: '全部', en: 'All' },
                      { id: 'embedding', zh: '语义向量', en: 'Embedding' },
                      { id: 'rerank', zh: '搜索精排', en: 'Rerank' },
                      { id: 'llm', zh: '对话与翻译', en: 'LLM / Chat' },
                    ] as const
                  ).map((tab) => {
                    const active = presetCapFilter === tab.id;
                    return (
                      <button
                        key={tab.id}
                        type="button"
                        data-modal-cap={tab.id}
                        onClick={() => setPresetCapFilter(tab.id)}
                        className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-[13px] transition-colors cursor-pointer ${
                          active
                            ? 'bg-brand-soft text-brand font-medium'
                            : 'text-muted hover:bg-subtle hover:text-ink'
                        }`}
                      >
                        <span>{locale === 'zh' ? tab.zh : tab.en}</span>
                        <span className="font-mono text-xs opacity-75 tabular">
                          {presetCapCounts[tab.id]}
                        </span>
                      </button>
                    );
                  })}
                </div>

                <div className="inline-flex items-center gap-0.5 rounded-lg border border-hairline bg-surface p-0.5">
                  {(['all', 'T4', 'L4', 'G4', 'A100'] as const).map((g) => (
                    <button
                      key={g}
                      type="button"
                      onClick={() => setPresetGpuFilter(g)}
                      className={`rounded-md px-2 py-1 font-mono text-xs transition-colors cursor-pointer ${
                        presetGpuFilter === g
                          ? 'bg-brand-soft text-brand font-medium'
                          : 'text-muted hover:text-ink'
                      }`}
                    >
                      {g === 'all' ? (locale === 'zh' ? '全卡' : 'All') : g}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* Model Rows */}
            <div className="flex-1 overflow-y-auto divide-y divide-hairline">
              {filteredPresets.length === 0 ? (
                <div className="px-6 py-10 text-center space-y-2">
                  <p className="text-sm text-muted">
                    {locale === 'zh'
                      ? '没有匹配的内置模型。如需任意 Hugging Face 模型，可在主卡片底部展开「高级引擎参数」直接填写。'
                      : 'No built-in preset matches. You can enter any custom Hugging Face ID in Advanced Engine Parameters.'}
                  </p>
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => {
                      setModelModalOpen(false);
                      setAdvancedOpen(true);
                    }}
                  >
                    {locale === 'zh' ? '去填写自定义模型 ID' : 'Enter Custom Model ID'}
                  </Button>
                </div>
              ) : (
                modalPagination.pageItems.map((p) => {
                  const selected = p.model_name === modelName;
                  return (
                    <button
                      key={p.id}
                      type="button"
                      data-modal-model={p.id}
                      onClick={() => applyPreset(p)}
                      className={`w-full px-5 py-3.5 flex items-center justify-between gap-4 text-left transition-colors cursor-pointer ${
                        selected ? 'bg-brand-soft/60' : 'hover:bg-canvas'
                      }`}
                    >
                      <div className="flex items-center gap-3 min-w-0">
                        <ModelBrandLogo
                          logoKey={resolveLogoKeyForModelId(p.model_name)}
                          size="sm"
                          active={selected}
                        />
                        <div className="min-w-0">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="text-sm font-semibold text-ink">{p.shortName}</span>
                            <Badge
                              tone={
                                p.capability === 'embedding'
                                  ? 'brand'
                                  : p.capability === 'rerank'
                                    ? 'ok'
                                    : 'neutral'
                              }
                              mono={false}
                            >
                              {protocolLabel(p.capability, locale)}
                            </Badge>
                            {p.engine !== 'auto' && <Badge tone="neutral">{p.engine}</Badge>}
                          </div>
                          <p className="mt-0.5 text-[13px] text-muted truncate">
                            {locale === 'zh' ? p.descZh : p.descEn}
                          </p>
                        </div>
                      </div>

                      <div className="flex items-center gap-3 shrink-0">
                        <div className="text-right font-mono text-xs text-secondary tabular whitespace-nowrap">
                          <div className="font-semibold text-ink">
                            {p.accelerator} · {p.quantization}
                          </div>
                          <div className="text-muted">
                            {p.paramsLabel} · {formatEst15MinCu(p.accelerator)}
                          </div>
                        </div>
                        {selected && (
                          <CheckCircle className="h-5 w-5 text-brand shrink-0" weight="fill" />
                        )}
                      </div>
                    </button>
                  );
                })
              )}
            </div>

            {/* Modal Pagination Footer */}
            <Pagination
              page={modalPagination.page}
              pageSize={modalPagination.pageSize}
              totalItems={modalPagination.totalItems}
              onPageChange={modalPagination.setPage}
              onPageSizeChange={modalPagination.setPageSize}
              pageSizeOptions={modalPagination.pageSizeOptions}
              locale={locale}
              variant="footer"
              compact
              testId="pagination-endpoint-modal"
            />
            </div>
          </div>,
          document.body
        )}

      {/* =====================================================================
          EDIT ENDPOINT MODAL (PATCH /api/v1/endpoints/{id})
         ===================================================================== */}
      {editingEp &&
        typeof document !== 'undefined' &&
        createPortal(
          <div
            className="fixed inset-0 z-50 flex items-center justify-center bg-ink/30 p-4 backdrop-blur-xs"
            role="dialog"
            aria-modal="true"
            aria-label={locale === 'zh' ? '编辑端点配置' : 'Edit Endpoint Configuration'}
            onMouseDown={(e) => {
              if (e.target === e.currentTarget) setEditingEp(null);
            }}
            data-testid="ep-edit-modal"
          >
            <div
              ref={editModalPanelRef}
              className="flex max-h-[90vh] w-full max-w-[560px] flex-col overflow-hidden rounded-2xl border border-hairline bg-surface shadow-popover animate-panel"
            >
              <div className="flex shrink-0 items-center justify-between gap-3 border-b border-hairline px-5 py-4">
                <div>
                  <h2 className="text-base font-semibold text-ink">
                    {locale === 'zh'
                      ? `编辑端点配置 · ${editingEp.id}`
                      : `Edit Endpoint · ${editingEp.id}`}
                  </h2>
                  <p className="text-xs text-muted mt-0.5">
                    {editingEp.state === 'sleeping'
                      ? locale === 'zh'
                        ? '当前处于休眠态，可修改运行模式、每日预算以及模型/量化/显卡参数'
                        : 'Endpoint is sleeping — all lifecycle, budget, and runtime fields can be updated'
                      : locale === 'zh'
                        ? '当前处于活跃态：运行模式、空闲休眠时长与日 CU 上限可热修改；如需更换模型/量化/显卡，请先暂停休眠'
                        : 'Endpoint is active — mode, idle TTL, and daily CU cap can be hot-edited; sleep first to change model/quantization/GPU'}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setEditingEp(null)}
                  aria-label={locale === 'zh' ? '关闭弹窗' : 'Close dialog'}
                  className="flex h-8 w-8 items-center justify-center rounded-lg text-muted hover:bg-subtle hover:text-ink transition-colors cursor-pointer"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>

              <div className="flex-1 overflow-y-auto p-5 space-y-4">
                {/* Lifecycle Mode */}
                <div className="space-y-1.5">
                  <span className="text-[13px] font-medium text-secondary">
                    {locale === 'zh' ? '运行模式' : 'Lifecycle Mode'}
                  </span>
                  <div className="grid grid-cols-2 gap-2">
                    {(
                      [
                        {
                          id: 'always_on',
                          zh: '常驻 API (Colab 保活)',
                          en: 'Always-On (Colab)',
                          descZh: '无 15 分钟空闲回收，自动保活与自愈',
                          descEn: 'Keep-alive + self-heal, no idle eviction',
                        },
                        {
                          id: 'scale_to_zero',
                          zh: '按需自动休眠 (0 CU)',
                          en: 'Scale-to-Zero',
                          descZh: '空闲超时自动释放回 0 CU',
                          descEn: 'Auto-sleeps to 0 CU when idle',
                        },
                      ] as const
                    ).map((m) => (
                      <button
                        key={m.id}
                        type="button"
                        data-testid={`edit-mode-${m.id}`}
                        onClick={() => setEditMode(m.id)}
                        className={`rounded-xl border p-3 text-left transition-colors cursor-pointer ${
                          editMode === m.id
                            ? 'border-brand-border bg-brand-soft/60 text-ink'
                            : 'border-hairline bg-canvas text-secondary hover:bg-subtle'
                        }`}
                      >
                        <div className="text-sm font-semibold">{locale === 'zh' ? m.zh : m.en}</div>
                        <div className="text-xs text-muted mt-0.5">
                          {locale === 'zh' ? m.descZh : m.descEn}
                        </div>
                      </button>
                    ))}
                  </div>
                </div>

                {/* Hot-editable guardrails */}
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <label className="block space-y-1">
                    <span className="text-[13px] font-medium text-secondary">
                      {locale === 'zh' ? '每日 CU 上限 (0.5–500)' : 'Daily CU Cap (0.5–500)'}
                    </span>
                    <input
                      type="number"
                      min={0.5}
                      max={500}
                      step={0.5}
                      data-testid="edit-max-daily-cu"
                      value={editMaxDailyCu}
                      onChange={(e) => setEditMaxDailyCu(Number(e.target.value))}
                      className="h-9 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none"
                    />
                    <span className="text-[11px] text-muted">
                      {formatHoursForCu(editMaxDailyCu, editAccelerator, locale)}
                    </span>
                  </label>

                  <label className="block space-y-1">
                    <span className="text-[13px] font-medium text-secondary">
                      {locale === 'zh' ? '空闲休眠时长（按需模式生效）' : 'Idle Sleep TTL (Scale-to-Zero)'}
                    </span>
                    <div className="relative">
                      <select
                        value={editIdleTtl}
                        onChange={(e) => setEditIdleTtl(Number(e.target.value))}
                        className="h-9 w-full appearance-none rounded-xl border border-hairline bg-canvas pl-3 pr-7 text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none cursor-pointer"
                      >
                        {IDLE_TTL_OPTIONS.map((opt) => (
                          <option key={opt.seconds} value={opt.seconds}>
                            {locale === 'zh' ? opt.zh : opt.en}
                          </option>
                        ))}
                      </select>
                      <CaretDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                    </div>
                  </label>
                </div>

                {/* Sleeping-only runtime fields */}
                <div className="rounded-xl border border-hairline bg-canvas/70 p-3.5 space-y-3">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-secondary">
                      {locale === 'zh' ? '模型与显存参数' : 'Model & Runtime Parameters'}
                    </span>
                    {editingEp.state !== 'sleeping' && (
                      <span className="text-warn font-medium">
                        {locale === 'zh' ? '需先休眠才能修改' : 'Sleep endpoint first to edit'}
                      </span>
                    )}
                  </div>

                  <label className="block space-y-1">
                    <span className="text-xs font-medium text-secondary">
                      {locale === 'zh' ? 'Hugging Face 模型 ID' : 'Hugging Face Model ID'}
                    </span>
                    <input
                      type="text"
                      disabled={editingEp.state !== 'sleeping'}
                      value={editModelName}
                      onChange={(e) => setEditModelName(e.target.value)}
                      className="h-9 w-full rounded-xl border border-hairline bg-surface px-3 font-mono text-xs text-ink disabled:opacity-55 focus:border-brand focus:outline-none"
                    />
                  </label>

                  <div className="grid grid-cols-2 gap-2.5">
                    <label className="block space-y-1">
                      <span className="text-xs font-medium text-secondary">
                        {locale === 'zh' ? '推理引擎' : 'Engine'}
                      </span>
                      <select
                        disabled={editingEp.state !== 'sleeping'}
                        value={editEngine}
                        onChange={(e) => setEditEngine(e.target.value as EngineKind)}
                        className="h-9 w-full rounded-xl border border-hairline bg-surface px-2.5 font-mono text-xs text-ink disabled:opacity-55 focus:border-brand focus:outline-none"
                      >
                        <option value="auto">auto</option>
                        <option value="llamacpp">llamacpp</option>
                        <option value="vllm">vllm</option>
                        <option value="strata">strata</option>
                        <option value="magnitude">magnitude</option>
                      </select>
                    </label>

                    <label className="block space-y-1">
                      <span className="text-xs font-medium text-secondary">
                        {locale === 'zh' ? '固定 Revision' : 'Revision'}
                      </span>
                      <input
                        type="text"
                        disabled={editingEp.state !== 'sleeping'}
                        value={editModelRevision}
                        onChange={(e) => setEditModelRevision(e.target.value)}
                        placeholder="main / commit sha"
                        className="h-9 w-full rounded-xl border border-hairline bg-surface px-2.5 font-mono text-xs text-ink disabled:opacity-55 focus:border-brand focus:outline-none"
                      />
                    </label>
                  </div>

                  {(editEngine === 'llamacpp' || editModelFile.toLowerCase().endsWith('.gguf')) && (
                    <label className="block space-y-1">
                      <span className="text-xs font-medium text-secondary">
                        {locale === 'zh' ? 'GGUF 权重文件 (model_file)' : 'GGUF File (model_file)'}
                      </span>
                      <input
                        type="text"
                        disabled={editingEp.state !== 'sleeping'}
                        value={editModelFile}
                        onChange={(e) => setEditModelFile(e.target.value)}
                        placeholder="e.g. Hy-MT3-7B-Q4_K_M.gguf"
                        className="h-9 w-full rounded-xl border border-hairline bg-surface px-3 font-mono text-xs text-ink disabled:opacity-55 focus:border-brand focus:outline-none"
                      />
                    </label>
                  )}

                  <div className="grid grid-cols-3 gap-2.5">
                    <label className="block space-y-1">
                      <span className="text-xs font-medium text-secondary">GPU</span>
                      <select
                        disabled={editingEp.state !== 'sleeping'}
                        value={editAccelerator}
                        onChange={(e) => setEditAccelerator(e.target.value)}
                        className="h-9 w-full rounded-xl border border-hairline bg-surface px-2.5 font-mono text-xs text-ink disabled:opacity-55 focus:border-brand focus:outline-none"
                      >
                        {['T4', 'L4', 'G4', 'A100', 'H100'].map((g) => (
                          <option key={g} value={g}>
                            {g}
                          </option>
                        ))}
                      </select>
                    </label>

                    {editEngine === 'llamacpp' || editModelFile.toLowerCase().endsWith('.gguf') ? (
                      <label className="block space-y-1">
                        <span className="text-xs font-medium text-secondary">KV Cache</span>
                        <select
                          disabled={editingEp.state !== 'sleeping'}
                          value={editKvCacheType}
                          onChange={(e) => setEditKvCacheType(e.target.value as KvCacheType)}
                          className="h-9 w-full rounded-xl border border-hairline bg-surface px-2.5 font-mono text-xs text-ink disabled:opacity-55 focus:border-brand focus:outline-none"
                        >
                          <option value="f16">f16</option>
                          <option value="q8_0">q8_0</option>
                          <option value="q4_0">q4_0</option>
                        </select>
                      </label>
                    ) : (
                      <label className="block space-y-1">
                        <span className="text-xs font-medium text-secondary">
                          {locale === 'zh' ? '量化' : 'Quant'}
                        </span>
                        <select
                          disabled={editingEp.state !== 'sleeping'}
                          value={editQuantization}
                          onChange={(e) => setEditQuantization(e.target.value)}
                          className="h-9 w-full rounded-xl border border-hairline bg-surface px-2.5 font-mono text-xs text-ink disabled:opacity-55 focus:border-brand focus:outline-none"
                        >
                          {['auto', 'fp16', 'bf16', 'awq', 'gptq', 'fp8'].map((q) => (
                            <option key={q} value={q}>
                              {q}
                            </option>
                          ))}
                        </select>
                      </label>
                    )}

                    <label className="block space-y-1">
                      <span className="text-xs font-medium text-secondary">max_model_len</span>
                      <input
                        type="number"
                        min={512}
                        max={131072}
                        step={512}
                        disabled={editingEp.state !== 'sleeping'}
                        value={editMaxModelLen}
                        onChange={(e) => setEditMaxModelLen(e.target.value)}
                        placeholder="auto"
                        className="h-9 w-full rounded-xl border border-hairline bg-surface px-2.5 font-mono text-xs text-ink disabled:opacity-55 focus:border-brand focus:outline-none"
                      />
                    </label>
                  </div>

                  {/* Edit modal fallback ladder & hunting config */}
                  <div className="rounded-xl border border-hairline bg-canvas p-2.5 space-y-2">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-medium text-secondary">
                        {locale === 'zh' ? '显卡回退链 & 蹲卡' : 'Fallback Ladder & Hunting'}
                      </span>
                      <label className="inline-flex items-center gap-1.5 text-xs text-secondary">
                        <input
                          type="checkbox"
                          disabled={editingEp.state !== 'sleeping'}
                          checked={editHuntEnabled}
                          onChange={(e) => setEditHuntEnabled(e.target.checked)}
                          className="rounded border-hairline accent-brand"
                        />
                        {locale === 'zh' ? '启用蹲卡' : 'Hunt GPU'}
                      </label>
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5">
                      {editFallbackTiers.map((tier, idx) => (
                        <span
                          key={`${tier.accelerator}-${idx}`}
                          className="inline-flex items-center gap-1 rounded-md border border-hairline bg-surface px-1.5 py-0.5 font-mono text-[11px]"
                        >
                          {tier.accelerator}
                          {tier.high_mem ? '(HM)' : ''}
                          {editingEp.state === 'sleeping' && (
                            <button
                              type="button"
                              onClick={() =>
                                setEditFallbackTiers((prev) => prev.filter((_, i) => i !== idx))
                              }
                              className="text-muted hover:text-danger cursor-pointer"
                            >
                              ×
                            </button>
                          )}
                        </span>
                      ))}
                      {editingEp.state === 'sleeping' && (
                        <button
                          type="button"
                          onClick={() =>
                            setEditFallbackTiers([
                              { accelerator: 'L4', high_mem: false },
                              { accelerator: 'A100', high_mem: true },
                              { accelerator: 'T4', high_mem: false },
                            ])
                          }
                          className="rounded-md border border-dashed border-brand-border px-1.5 py-0.5 text-[11px] text-brand cursor-pointer"
                        >
                          L4→A100(HM)→T4
                        </button>
                      )}
                    </div>
                  </div>

                  {(editEngine === 'llamacpp' || editModelFile.toLowerCase().endsWith('.gguf')) && (
                    <div className="grid grid-cols-3 gap-2.5">
                      <label className="block space-y-1">
                        <span className="text-xs font-medium text-secondary">n_gpu_layers</span>
                        <input
                          type="number"
                          min={-1}
                          max={256}
                          disabled={editingEp.state !== 'sleeping'}
                          value={editNGpuLayers}
                          onChange={(e) => setEditNGpuLayers(Number(e.target.value))}
                          className="h-9 w-full rounded-xl border border-hairline bg-surface px-2.5 font-mono text-xs text-ink disabled:opacity-55 focus:border-brand focus:outline-none"
                        />
                      </label>
                      <label className="block space-y-1">
                        <span className="text-xs font-medium text-secondary">parallel_slots</span>
                        <input
                          type="number"
                          min={1}
                          max={16}
                          disabled={editingEp.state !== 'sleeping'}
                          value={editParallelSlots}
                          onChange={(e) => setEditParallelSlots(Number(e.target.value))}
                          className="h-9 w-full rounded-xl border border-hairline bg-surface px-2.5 font-mono text-xs text-ink disabled:opacity-55 focus:border-brand focus:outline-none"
                        />
                      </label>
                      <label className="flex items-end pb-2 gap-2 cursor-pointer">
                        <input
                          type="checkbox"
                          disabled={editingEp.state !== 'sleeping'}
                          checked={editFlashAttn}
                          onChange={(e) => setEditFlashAttn(e.target.checked)}
                          className="h-4 w-4 rounded border-hairline accent-brand"
                        />
                        <span className="text-xs font-medium text-secondary">Flash Attn</span>
                      </label>
                    </div>
                  )}

                  {editingEp.state === 'sleeping' && (
                    <label className="flex items-center gap-2 pt-1 text-xs text-secondary cursor-pointer">
                      <input
                        type="checkbox"
                        checked={editAllowRiskyDeploy}
                        onChange={(e) => setEditAllowRiskyDeploy(e.target.checked)}
                        className="h-4 w-4 rounded border-hairline accent-brand"
                      />
                      <span>
                        {locale === 'zh'
                          ? '如变更后的配置存在非确定性风险，允许试部署 (allow_risky_deploy)'
                          : 'Allow trial deployment if updated runtime config has non-deterministic risks'}
                      </span>
                    </label>
                  )}
                </div>
              </div>

              <div className="flex shrink-0 items-center justify-end gap-2 border-t border-hairline bg-canvas/60 px-5 py-3.5">
                <Button variant="ghost" size="sm" onClick={() => setEditingEp(null)}>
                  {locale === 'zh' ? '取消' : 'Cancel'}
                </Button>
                <Button
                  variant="primary"
                  size="sm"
                  data-testid="ep-edit-save-btn"
                  disabled={savingEdit || !Number.isFinite(editMaxDailyCu) || editMaxDailyCu < 0.5}
                  onClick={() => void handleSaveEdit()}
                >
                  {savingEdit
                    ? locale === 'zh'
                      ? '保存中…'
                      : 'Saving…'
                    : locale === 'zh'
                      ? '保存更改'
                      : 'Save Changes'}
                </Button>
              </div>
            </div>
          </div>,
          document.body
        )}
    </div>
  );
};

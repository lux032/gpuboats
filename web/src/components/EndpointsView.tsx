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
  ApiError,
  type AccountRecord,
  type ApiClient,
  type ModelEndpointRecord,
  ProviderInfo,
} from '../lib/api';
import { providerSupportsEndpoints } from '../lib/billing';
import { formatEndpointState, type Locale } from '../lib/i18n';
import { ModelBrandLogo, resolveLogoKeyForModelId } from './ModelBrandLogo';
import {
  formatEst15MinCu,
  FULL_MODEL_CATALOG,
  type EndpointPrefill,
} from './QuickStartView';
import {
  Pagination,
  TABLE_PAGE_SIZES,
  useClientPagination,
} from './ui/Pagination';
import { Badge, Button, Card, EmptyState, ErrorNotice } from './ui/primitives';

type CapabilityKind = 'embedding' | 'rerank' | 'llm';
type EngineKind = 'auto' | 'vllm' | 'strata' | 'magnitude';
type PopoverKind = 'protocol' | 'idle' | 'cu' | null;
type CodeLang = 'python' | 'curl' | 'ts';
type PageTab = 'create' | 'list';

const MODAL_MODEL_PAGE_SIZES = [6, 12, 36] as const;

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
  idle_ttl_seconds: number;
  max_daily_cu: number;
  descZh: string;
  descEn: string;
}

const ALL_ENDPOINT_PRESETS: EndpointPresetItem[] = FULL_MODEL_CATALOG.filter(
  (m): m is typeof m & { endpointCap: CapabilityKind } => Boolean(m.endpointCap)
).map((m) => {
  const quant = m.defaultQuant === 'awq-4bit' ? 'awq' : m.defaultQuant;
  const maxDailyCu =
    m.preferredGpu === 'G4' || m.preferredGpu === 'A100'
      ? 12.0
      : m.preferredGpu === 'L4'
        ? 8.0
        : 4.0;
  return {
    id:
      m.endpointSlug ??
      `ep-${m.id.split('/').pop()?.toLowerCase().replace(/[^a-z0-9]+/g, '-').slice(0, 28) ?? 'model'}`,
    name: `${m.shortName} (${m.preferredGpu})`,
    shortName: m.shortName,
    vendor: m.vendor,
    capability: m.endpointCap,
    engine: m.endpointEngine ?? 'auto',
    model_name: m.id,
    quantization: quant,
    accelerator: m.preferredGpu,
    t4Fit: m.t4Fit,
    paramsLabel: m.paramsLabel,
    idle_ttl_seconds:
      m.endpointEngine === 'strata' || m.endpointEngine === 'magnitude' ? 600 : 300,
    max_daily_cu: maxDailyCu,
    descZh: m.descZh,
    descEn: m.descEn,
  };
});

const QUICK_SCENARIO_CHIPS: ReadonlyArray<{
  slug: string;
  tagZh: string;
  tagEn: string;
  label: string;
}> = [
  { slug: 'ep-embeddinggemma-2', tagZh: '语义检索', tagEn: 'Embeddings', label: 'EmbeddingGemma 2' },
  { slug: 'ep-jina-rerank-35', tagZh: '搜索精排', tagEn: 'Rerank', label: 'Jina Reranker v3.5' },
  { slug: 'ep-qwen35-4b', tagZh: '轻量对话', tagEn: 'Light Chat', label: 'Qwen3.5-4B' },
  { slug: 'ep-qwen4-35b-strata', tagZh: '分层 MoE', tagEn: 'Tiered MoE', label: 'Qwen4-35B' },
  { slug: 'ep-joyai-vl-interaction', tagZh: '实时视觉', tagEn: 'Realtime VL', label: 'JoyAI-VL 8B' },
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
  { seconds: 600, zh: '10 分钟', en: '10 min', hintZh: '适合批处理或大模型', hintEn: 'Great for batch / larger models' },
  { seconds: 900, zh: '15 分钟', en: '15 min', hintZh: '减少高频冷启动', hintEn: 'Fewer cold starts' },
];

const DAILY_CU_OPTIONS: ReadonlyArray<{
  value: number;
  zh: string;
  en: string;
  hintZh: string;
  hintEn: string;
}> = [
  { value: 4, zh: '4 CU', en: '4 CU', hintZh: '轻量个人 / 日常检索', hintEn: 'Light personal usage' },
  { value: 8, zh: '8 CU', en: '8 CU', hintZh: '中频站点 / L4 推荐', hintEn: 'Moderate traffic / L4' },
  { value: 15, zh: '15 CU', en: '15 CU', hintZh: '高频批量 / 大卡突发', hintEn: 'Heavy burst / large GPU' },
  { value: 30, zh: '30 CU', en: '30 CU', hintZh: '大额项目日熔断上限', hintEn: 'High daily cap' },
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
  if (engine === 'strata' || engine === 'magnitude') return 55;
  if (accelerator === 'A100' || accelerator === 'G4' || accelerator === 'H100') return 45;
  if (accelerator === 'L4') return 35;
  if (accelerator === 'CPU') return 15;
  return 25;
}

function endpointTone(state: string) {
  if (state === 'warm') return 'ok' as const;
  if (state === 'warming' || state === 'draining' || state === 'stopping') return 'warn' as const;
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
  },
  lang: CodeLang,
  origin: string,
  locale: Locale
): string {
  const baseUrl = `${origin}/api/v1/endpoints/${ep.id}`;
  const fullUrl = `${baseUrl}/${protocolPath(ep.capability)}`;
  const idleMin = Math.max(1, Math.round(ep.idle_ttl_seconds / 60));

  if (ep.capability === 'embedding') {
    if (lang === 'python') {
      return `from openai import OpenAI

# ${locale === 'zh' ? `闲置 0 CU，请求到达自动唤醒 (${ep.accelerator})` : `0 CU idle, auto-wakes on request (${ep.accelerator})`}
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

# ${locale === 'zh' ? `Cohere /rerank 协议兼容 · 空闲 ${idleMin} 分钟自动休眠` : `Cohere /rerank compatible · sleeps after ${idleMin}m idle`}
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

# ${locale === 'zh' ? `OpenAI Chat 兼容 · 空闲 ${idleMin} 分钟自动归零 (${ep.accelerator})` : `OpenAI Chat compatible · auto-sleeps after ${idleMin}m (${ep.accelerator})`}
client = OpenAI(
  base_url="${baseUrl}",
  api_key="gb_live_YOUR_SCOPED_KEY",
)

res = client.chat.completions.create(
  model="${ep.model_name}",
  messages=[{"role": "user", "content": "Explain Scale-to-Zero GPU endpoints"}],
  max_tokens=256,
)
print(res.choices[0].message.content)`;
  }
  if (lang === 'curl') {
    return `curl -X POST "${fullUrl}" \\
  -H "Authorization: Bearer gb_live_YOUR_SCOPED_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "${ep.model_name}",
    "messages": [{"role": "user", "content": "Explain Scale-to-Zero GPU endpoints"}],
    "max_tokens": 256
  }'`;
  }
  return `import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "${baseUrl}",
  apiKey: process.env.GPU_BOATS_API_KEY,
});

const res = await client.chat.completions.create({
  model: "${ep.model_name}",
  messages: [{ role: "user", content: "Explain Scale-to-Zero GPU endpoints" }],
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

  // Sentence Builder form state
  const [epId, setEpId] = useState('ep-embeddinggemma-2');
  const [epName, setEpName] = useState('EmbeddingGemma 2 (T4)');
  const [capability, setCapability] = useState<CapabilityKind>('embedding');
  const [engine, setEngine] = useState<EngineKind>('auto');
  const [accountId, setAccountId] = useState(accounts[0]?.id ?? '');
  const [modelName, setModelName] = useState('google/embeddinggemma-2');
  const [quantization, setQuantization] = useState('fp16');
  const [accelerator, setAccelerator] = useState('T4');
  const [idleTtl, setIdleTtl] = useState(300);
  const [maxDailyCu, setMaxDailyCu] = useState(4.0);

  // Interactive token popovers, modal & inline slug editing
  const [openPopover, setOpenPopover] = useState<PopoverKind>(null);
  const [modelModalOpen, setModelModalOpen] = useState(false);
  const [editingSlug, setEditingSlug] = useState(false);
  const [slugDraft, setSlugDraft] = useState('ep-embeddinggemma-2');
  const [customCuInput, setCustomCuInput] = useState('');
  const [advancedOpen, setAdvancedOpen] = useState(false);

  // 35-model picker modal filters
  const [presetCapFilter, setPresetCapFilter] = useState<'all' | CapabilityKind>('all');
  const [presetGpuFilter, setPresetGpuFilter] = useState<'all' | 'T4' | 'L4' | 'G4' | 'A100'>('all');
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
  const [copiedTarget, setCopiedTarget] = useState<'url' | 'code' | null>(null);

  const sentenceCardRef = useRef<HTMLDivElement | null>(null);
  const slugInputRef = useRef<HTMLInputElement | null>(null);
  const modalSearchRef = useRef<HTMLInputElement | null>(null);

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
    setIdleTtl(prefill.idle_ttl_seconds);
    setMaxDailyCu(prefill.max_daily_cu);
    setActiveTab('create');
    setPlaygroundEpId(null);
    onConsumePrefill?.();
  }, [prefill, onConsumePrefill, endpoints]);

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
    setIdleTtl(p.idle_ttl_seconds);
    setMaxDailyCu(p.max_daily_cu);
    setModelModalOpen(false);
    setOpenPopover(null);
  };

  const commitSlugEdit = () => {
    const cleaned = sanitizeSlug(slugDraft);
    const finalSlug = cleaned || epId || 'ep-model';
    setEpId(finalSlug);
    setSlugDraft(finalSlug);
    setEditingSlug(false);
  };

  const copyText = (text: string, which: 'url' | 'code') => {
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
      const created = await client.createEndpoint({
        id: cleanId,
        name: epName.trim() || `${displayModelShort} (${accelerator})`,
        capability,
        engine,
        account_id: activeAcc,
        model_name: modelName.trim(),
        quantization,
        accelerator,
        idle_ttl_seconds: idleTtl,
        max_session_seconds: 3600,
        max_daily_cu: maxDailyCu,
      });
      onNotify(
        'ok',
        locale === 'zh'
          ? `端点 ${created.id} 已创建（默认休眠 0 CU），现在可直接试跑或复制代码`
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
    const counts = { all: ALL_ENDPOINT_PRESETS.length, embedding: 0, rerank: 0, llm: 0 };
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
                ? '我的按需模型端点'
                : 'My On-Demand Endpoints'
              : activePlaygroundEp
                ? locale === 'zh'
                  ? '端点已就绪 · 在线试跑与接入'
                  : 'Endpoint Ready · Live Test & Integration'
                : locale === 'zh'
                  ? '用一句话配置按需模型端点'
                  : 'Configure an On-Demand Endpoint in One Sentence'}
          </h1>
          <p className="text-sm text-muted">
            {activeTab === 'list'
              ? locale === 'zh'
                ? '闲置自动休眠回 0 CU，外部项目调用 OpenAI / Cohere 标准接口时自动按需唤醒'
                : 'Auto-sleeps to 0 CU when idle; wakes on demand for OpenAI / Cohere requests'
              : activePlaygroundEp
                ? locale === 'zh'
                  ? '发一条真实测试请求验证按需唤醒，或直接复制标准兼容接入代码给外部项目'
                  : 'Send a live request to verify auto-wake, or copy compatible SDK snippets'
                : locale === 'zh'
                  ? '点击句子里的任意高亮词即可修改；创建后默认 0 CU 休眠，首次调用自动按需唤醒'
                  : 'Click any highlighted chip to customize; created sleeping at 0 CU and wakes on first call'}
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
                      ? `自然语言填空向导 · 全量 ${ALL_ENDPOINT_PRESETS.length} 款端点模型`
                      : `Sentence Builder · ${ALL_ENDPOINT_PRESETS.length} Endpoint Models`}
                  </span>
                </div>

                <div className="inline-flex max-w-full items-center gap-2 rounded-xl border border-hairline bg-canvas px-3 py-1.5 font-mono text-xs text-secondary">
                  <span className="font-semibold text-brand">POST</span>
                  <span className="truncate">{previewEndpointPath}</span>
                </div>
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

                    {/* Line 3: Idle Auto-Sleep */}
                    <div className="flex flex-wrap items-center gap-x-2.5 gap-y-2">
                      <span>无人调用超过</span>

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
                      <span>auto-sleep to</span>
                      <span className="inline-flex items-center rounded-xl border border-ok/25 bg-ok-soft px-2.5 py-0.5 font-mono text-[17px] font-semibold text-ok">
                        0 CU
                      </span>
                      <span>after</span>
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
                          ? `预计唤醒耗时 ~${estWake} 秒 · 唤醒后约 ${formatEst15MinCu(accelerator)} · 自动匹配 NVIDIA ${accelerator} · ${quantization}`
                          : `Est. cold wake ~${estWake}s · ${formatEst15MinCu(accelerator)} · NVIDIA ${accelerator} · ${quantization}`}
                      </span>
                      {engine !== 'auto' && <Badge tone="brand">{engine}</Badge>}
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
                      !hasAdminScope ||
                      !activeAcc ||
                      !sanitizeSlug(epId) ||
                      slugAlreadyExists ||
                      !modelName.trim()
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

                    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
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
                          {locale === 'zh' ? '精度 / 量化' : 'Quantization'}
                        </span>
                        <div className="relative">
                          <select
                            value={quantization}
                            onChange={(e) => setQuantization(e.target.value)}
                            className="h-9 w-full appearance-none rounded-xl border border-hairline bg-surface pl-3 pr-7 font-mono text-[13px] text-ink focus:border-brand focus:outline-none cursor-pointer"
                          >
                            {['auto', 'fp16', 'bf16', 'awq', 'fp8'].map((q) => (
                              <option key={q} value={q}>
                                {q}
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
                            value={engine}
                            onChange={(e) => setEngine(e.target.value as EngineKind)}
                            className="h-9 w-full appearance-none rounded-xl border border-hairline bg-surface pl-3 pr-7 font-mono text-[13px] text-ink focus:border-brand focus:outline-none cursor-pointer"
                          >
                            <option value="auto">auto</option>
                            <option value="vllm">vllm</option>
                            <option value="strata">strata</option>
                            <option value="magnitude">magnitude</option>
                          </select>
                          <CaretDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                        </div>
                      </label>
                    </div>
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
                  </div>
                  <div className="mt-0.5 font-mono text-xs text-muted truncate">
                    {activePlaygroundEp.model_name} · {activePlaygroundEp.accelerator} (
                    {activePlaygroundEp.quantization}) ·{' '}
                    {formatIdleLabel(activePlaygroundEp.idle_ttl_seconds, locale)}{' '}
                    {locale === 'zh' ? '自动休眠' : 'idle sleep'} ·{' '}
                    {activePlaygroundEp.daily_estimated_cu.toFixed(2)}/
                    {activePlaygroundEp.max_daily_cu.toFixed(1)} CU
                  </div>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2">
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
                    {locale === 'zh' ? '手动预热' : 'Wake Now'}
                  </Button>
                ) : (
                  <Button
                    variant="secondary"
                    size="sm"
                    disabled={isEndpointBusy(activePlaygroundEp.id) || !hasAdminScope}
                    onClick={() => void handleSleep(activePlaygroundEp)}
                  >
                    <MoonStars className="h-3.5 w-3.5" />
                    {locale === 'zh' ? '立即休眠 (0 CU)' : 'Sleep (0 CU)'}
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
                      { id: 'python', label: 'Python' },
                      { id: 'curl', label: 'cURL' },
                      { id: 'ts', label: 'TypeScript' },
                    ] as const
                  ).map((lang) => (
                    <button
                      key={lang.id}
                      type="button"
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

              {/* Endpoint URL Copy Bar */}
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
                        ? '复制地址'
                        : 'Copy URL'}
                  </span>
                </Button>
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
                          </div>
                          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-xs text-muted">
                            <span className="truncate max-w-[320px]">{ep.model_name}</span>
                            <span>
                              {ep.accelerator} · {ep.quantization}
                            </span>
                            <span>
                              {locale === 'zh'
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

                        {ep.state !== 'warm' && ep.state !== 'draining' ? (
                          <Button
                            variant="secondary"
                            size="sm"
                            disabled={isEndpointBusy(ep.id) || ep.state === 'stopping'}
                            onClick={() => void handleWake(ep)}
                          >
                            <Play className="h-3.5 w-3.5 text-brand" />
                            {locale === 'zh' ? '预热' : 'Wake'}
                          </Button>
                        ) : (
                          <Button
                            variant="secondary"
                            size="sm"
                            disabled={
                              isEndpointBusy(ep.id) || !hasAdminScope || ep.state === 'draining'
                            }
                            onClick={() => void handleSleep(ep)}
                          >
                            <MoonStars className="h-3.5 w-3.5" />
                            {ep.state === 'draining'
                              ? locale === 'zh'
                                ? '排空中…'
                                : 'Draining…'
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
                    ? `选择开源模型（全量 ${ALL_ENDPOINT_PRESETS.length} 款端点支持）`
                    : `Select Open-Source Model (${ALL_ENDPOINT_PRESETS.length} Endpoint-Ready)`}
                </h2>
                <p className="text-xs text-muted mt-0.5">
                  {locale === 'zh'
                    ? '选中后自动填充推荐协议、接口路径、显卡与休眠省钱规则'
                    : 'Auto-fills protocol, slug, GPU, and auto-sleep guardrails on selection'}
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
                          <div className="font-semibold text-ink">{p.accelerator}</div>
                          <div className="text-muted">{formatEst15MinCu(p.accelerator)}</div>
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
    </div>
  );
};

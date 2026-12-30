import type {
  AcceleratorPreflightItem,
  AcceleratorTierSpec,
  EndpointCapabilityKind,
  EndpointEngineKind,
  EndpointLifecycleMode,
  KvCacheType,
  ModelEndpointRecord,
  StudioScheduleTimezone,
} from '../../lib/api';
import type { Locale } from '../../lib/i18n';

export type CapabilityKind = EndpointCapabilityKind;
export type EngineKind = EndpointEngineKind;
export type CodeLang = 'plugin' | 'python' | 'curl' | 'ts';

export interface EndpointPresetItem {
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

export const ALL_ENDPOINT_PRESETS: EndpointPresetItem[] = [
  {
    id: 'ep-hy-mt3-1-8b',
    name: 'Hy-MT3-1.8B',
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
    idle_ttl_seconds: 1800,
    max_daily_cu: 25.0,
    descZh: '专用轻量多语种翻译模型，原生无思考干扰，T4/L4 极速低显存，适合高频翻译 API。',
    descEn: 'Dedicated 1.79B multilingual translator; ~3.6 GB FP16 on T4/L4, ideal for translation APIs.',
  },
  {
    id: 'ep-qwen25-7b-awq',
    name: 'Qwen2.5-7B-Instruct-AWQ',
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
    idle_ttl_seconds: 1800,
    max_daily_cu: 50.0,
    descZh: '官方预量化 AWQ 4-bit（非假量化），无 <think> 污染，高质量中英/多语种翻译与对话主力。',
    descEn: 'Official pre-quantized 7.6B AWQ (~5.6 GB); non-thinking, high-quality translation & chat.',
  },
  {
    id: 'ep-qwen25-3b',
    name: 'Qwen2.5-3B-Instruct',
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
    idle_ttl_seconds: 1800,
    max_daily_cu: 50.0,
    descZh: '零量化风险 FP16 轻量指令模型，支持 8K 上下文，冷启动快、兼容性极稳。',
    descEn: 'Zero-quant-risk 3.09B FP16 instruct model with 8K context headroom and fast cold start.',
  },
  {
    id: 'ep-qwen3-4b',
    name: 'Qwen3-4B-Instruct-2507',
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
    idle_ttl_seconds: 1800,
    max_daily_cu: 50.0,
    descZh: '新一代非思考版 Qwen3 4B 指令模型，原生无需 trust_remote_code，T4/L4 稳定运行。',
    descEn: 'Non-thinking Qwen3 4B instruct checkpoint (auto_map=false); clean FP16 output.',
  },
  {
    id: 'ep-bge-m3',
    name: 'BGE-M3',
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
    idle_ttl_seconds: 900,
    max_daily_cu: 15.0,
    descZh: 'MIT 商用无忧百语种检索向量基线，T4/L4 FP16 极速启动与稳定推理。',
    descEn: 'MIT 100+ language retrieval embedding baseline; fast & rock-solid FP16.',
  },
  {
    id: 'ep-qwen3-embed-06b',
    name: 'Qwen3-Embedding-0.6B',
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
    idle_ttl_seconds: 900,
    max_daily_cu: 15.0,
    descZh: 'Apache 2.0 现代轻量向量模型，32K 上下文支持，仅占 ~1.2GB 显存。',
    descEn: 'Apache 2.0 modern 0.6B embedding with 32K context support and tiny ~1.2 GB footprint.',
  },
  {
    id: 'ep-bge-rerank-v2',
    name: 'BGE Reranker v2 M3',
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
    idle_ttl_seconds: 900,
    max_daily_cu: 15.0,
    descZh: 'Apache 2.0 多语言 Cross-Encoder 搜索精排基线，开箱即用。',
    descEn: 'Apache 2.0 multilingual CrossEncoder reranker; works out-of-the-box.',
  },
];

export const QUICK_SCENARIO_CHIPS: ReadonlyArray<{
  slug: string;
  tagZh: string;
  tagEn: string;
  label: string;
}> = [
  { slug: 'ep-hy-mt3-1-8b', tagZh: '极速翻译', tagEn: 'Fast Translate', label: 'Hy-MT3-1.8B' },
  { slug: 'ep-qwen25-7b-awq', tagZh: '高质对话/翻译', tagEn: 'Quality AWQ', label: 'Qwen2.5-7B-AWQ' },
  { slug: 'ep-bge-m3', tagZh: '语义检索', tagEn: 'Embeddings', label: 'BGE-M3' },
  { slug: 'ep-bge-rerank-v2', tagZh: '搜索精排', tagEn: 'Rerank', label: 'BGE Reranker v2' },
];

/** Protocols exposed in the Model Endpoints creation workbench (Image belongs to Media Studio). */
export const WORKBENCH_PROTOCOL_OPTIONS: ReadonlyArray<{
  id: 'llm' | 'embedding' | 'rerank';
  zh: string;
  en: string;
  pathSuffix: string;
  hintZh: string;
  hintEn: string;
}> = [
  {
    id: 'llm',
    zh: '对话与翻译',
    en: 'Chat / LLM',
    pathSuffix: 'chat/completions',
    hintZh: 'OpenAI /chat/completions · 问答、翻译与工具调用',
    hintEn: 'OpenAI /chat/completions · chat, translate, tools',
  },
  {
    id: 'embedding',
    zh: '语义向量',
    en: 'Embeddings',
    pathSuffix: 'embeddings',
    hintZh: 'OpenAI /embeddings · 知识库检索与向量化',
    hintEn: 'OpenAI /embeddings · semantic search & RAG',
  },
  {
    id: 'rerank',
    zh: '搜索精排',
    en: 'Rerank',
    pathSuffix: 'rerank',
    hintZh: 'Cohere / Jina /rerank · 搜索相关度重排',
    hintEn: 'Cohere / Jina /rerank · relevance reranking',
  },
];

/** Distinct sentinel value for 24h Always-On (distinguished from scale_to_zero with idle_ttl=0). */
export const SLEEP_SENTINEL_ALWAYS_ON = -1;

export const UNIFIED_IDLE_SLEEP_OPTIONS: ReadonlyArray<{
  seconds: number;
  zh: string;
  en: string;
  hintZh: string;
  hintEn: string;
}> = [
  {
    seconds: 300,
    zh: '5 分钟无调用自动休眠',
    en: '5 min idle sleep',
    hintZh: '极速释放回 0 CU，适合低频零星调用',
    hintEn: 'Fastest release to 0 CU for sparse bursts',
  },
  {
    seconds: 900,
    zh: '15 分钟无调用自动休眠',
    en: '15 min idle sleep',
    hintZh: '轻量按需，减少短时间反复冷启动',
    hintEn: 'Light on-demand, avoids quick cold restarts',
  },
  {
    seconds: 1800,
    zh: '30 分钟无调用自动休眠',
    en: '30 min idle sleep',
    hintZh: '适合常规间歇式对话或开发联调',
    hintEn: 'Balanced for intermittent chat & dev work',
  },
  {
    seconds: 3600,
    zh: '1 小时无调用自动休眠（自动保活防断连）',
    en: '1 hour idle sleep (keep-alive)',
    hintZh: '空闲窗口内自动发送轻量 /healthz 保活，满 1h 释放 0 CU',
    hintEn: 'Keeps Colab alive during 1h window, then sleeps to 0 CU',
  },
  {
    seconds: 7200,
    zh: '2 小时无调用自动休眠（自动保活防断连）',
    en: '2 hours idle sleep (keep-alive)',
    hintZh: '自动保活避免 Colab 90m 空闲回收，满 2h 释放 0 CU',
    hintEn: 'Prevents Colab 90m eviction, sleeps at 2h idle',
  },
  {
    seconds: 14400,
    zh: '4 小时无调用自动休眠（保卡推荐）',
    en: '4 hours idle sleep (Keep GPU)',
    hintZh: '大卡抢到不易，自动保活 4h 内随调随用，超时归零',
    hintEn: 'Hold scarce GPUs warm for 4h with keep-alive, then 0 CU',
  },
  {
    seconds: 21600,
    zh: '6 小时无调用自动休眠',
    en: '6 hours idle sleep',
    hintZh: '半天工作日长保卡窗口 + 自动保活',
    hintEn: 'Half-day warm hold with automatic keep-alive',
  },
  {
    seconds: 43200,
    zh: '12 小时无调用自动休眠（长驻保卡）',
    en: '12 hours idle sleep (Long hold)',
    hintZh: '全天工作时段保卡 + 自动保活，夜间自动释放',
    hintEn: 'Full workday GPU hold with keep-alive, sleeps overnight',
  },
  {
    seconds: SLEEP_SENTINEL_ALWAYS_ON,
    zh: '不自动休眠（24h 常驻自愈）',
    en: 'Always-On (24h Keep-Alive + Self-Heal)',
    hintZh: '全天持续保活并在 12h 掉线后自动重拉，仅手动或达每日 CU 护栏暂停',
    hintEn: 'Continuous keep-alive & drop self-heal; stops only manually or at CU cap',
  },
];

export const SCHEDULE_TZ_OPTIONS: ReadonlyArray<{
  tz: StudioScheduleTimezone;
  code: string;
  zh: string;
  en: string;
}> = [
  { tz: 'Asia/Singapore', code: 'SGT', zh: '新加坡时间 (SGT · UTC+8)', en: 'Singapore (SGT · UTC+8)' },
  { tz: 'Asia/Tokyo', code: 'JST', zh: '东京时间 (JST · UTC+9)', en: 'Tokyo (JST · UTC+9)' },
];

export function formatLiveClockInTz(tz: StudioScheduleTimezone): string {
  try {
    return new Intl.DateTimeFormat('zh-CN', {
      timeZone: tz,
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
      hour12: false,
    }).format(new Date());
  } catch {
    return '--:--:--';
  }
}

export function defaultTomorrowDate(tz: StudioScheduleTimezone = 'Asia/Singapore'): string {
  try {
    return new Intl.DateTimeFormat('en-CA', {
      timeZone: tz,
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
    }).format(new Date(Date.now() + 86_400_000));
  } catch {
    return new Date(Date.now() + 86_400_000).toISOString().slice(0, 10);
  }
}

export function isOnceScheduleInFuture(
  dateStr: string,
  timeHhmm: string,
  tz: StudioScheduleTimezone
): boolean {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(dateStr) || !/^\d{2}:\d{2}$/.test(timeHhmm)) {
    return false;
  }
  try {
    const now = new Date();
    const parts = new Intl.DateTimeFormat('en-CA', {
      timeZone: tz,
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      hour12: false,
    }).formatToParts(now);
    const get = (t: string) => parts.find((p) => p.type === t)?.value ?? '00';
    const curKey = `${get('year')}-${get('month')}-${get('day')}T${get('hour')}:${get('minute')}`;
    return `${dateStr}T${timeHhmm}` > curKey;
  } catch {
    return true;
  }
}

export async function copyToClipboard(text: string): Promise<boolean> {
  if (!text || typeof navigator === 'undefined' || !navigator.clipboard?.writeText) {
    return false;
  }
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    return false;
  }
}

export function sleepOptionToLifecycle(seconds: number): {
  lifecycle_mode: EndpointLifecycleMode;
  idle_ttl_seconds: number;
  max_session_seconds: number;
} {
  if (seconds === SLEEP_SENTINEL_ALWAYS_ON) {
    return {
      lifecycle_mode: 'always_on',
      idle_ttl_seconds: 0,
      max_session_seconds: 43200,
    };
  }
  if (seconds <= 0) {
    return {
      lifecycle_mode: 'scale_to_zero',
      idle_ttl_seconds: 0,
      max_session_seconds: 43200,
    };
  }
  return {
    lifecycle_mode: 'scale_to_zero',
    idle_ttl_seconds: seconds,
    max_session_seconds: Math.max(43200, seconds),
  };
}

export function endpointToSleepOption(ep: {
  lifecycle_mode?: EndpointLifecycleMode;
  idle_ttl_seconds: number;
}): number {
  if (ep.lifecycle_mode === 'always_on') {
    return SLEEP_SENTINEL_ALWAYS_ON;
  }
  if (ep.idle_ttl_seconds <= 0) {
    return 0;
  }
  return ep.idle_ttl_seconds;
}

export function formatUnifiedSleepShort(
  ep: { lifecycle_mode?: EndpointLifecycleMode; idle_ttl_seconds: number },
  locale: Locale
): string {
  if (ep.lifecycle_mode === 'always_on') {
    return locale === 'zh' ? '24h 常驻自愈' : '24h Always-On';
  }
  if (ep.idle_ttl_seconds <= 0) {
    return locale === 'zh' ? '仅手动/护栏休眠' : 'Manual / CU Cap';
  }
  const sec = ep.idle_ttl_seconds;
  if (sec >= 3600 && sec % 3600 === 0) {
    const hrs = sec / 3600;
    return locale === 'zh'
      ? `空闲 ${hrs}h 休眠${sec > 1800 ? '·保活' : ''}`
      : `${hrs}h idle${sec > 1800 ? ' · keep-alive' : ''}`;
  }
  const mins = Math.max(1, Math.round(sec / 60));
  return locale === 'zh' ? `空闲 ${mins}m 休眠` : `${mins}m idle sleep`;
}

export function sanitizeSlug(raw: string): string {
  const cleaned = raw
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9-]+/g, '-')
    .replace(/^-+|-+$/g, '');
  return cleaned.slice(0, 48);
}

export function makeUniqueSlug(baseSlug: string, existing: ModelEndpointRecord[]): string {
  const base = sanitizeSlug(baseSlug) || 'ep-model';
  const taken = new Set(existing.map((e) => e.id));
  if (!taken.has(base)) return base;
  for (let i = 2; i < 100; i += 1) {
    const candidate = `${base}-${i}`.slice(0, 48);
    if (!taken.has(candidate)) return candidate;
  }
  return `${base}-${Date.now().toString().slice(-4)}`.slice(0, 48);
}

export function protocolPath(cap: CapabilityKind): string {
  if (cap === 'audio') return 'audio/stem-fission';
  if (cap === 'embedding') return 'embeddings';
  if (cap === 'rerank') return 'rerank';
  if (cap === 'image') return 'images/generations';
  return 'chat/completions';
}

export function protocolLabel(cap: CapabilityKind, locale: Locale): string {
  if (cap === 'audio') return locale === 'zh' ? '人声分离' : 'Vocal separation';
  if (cap === 'image') {
    return locale === 'zh' ? '图像画室 API' : 'Image Studio API';
  }
  const hit = WORKBENCH_PROTOCOL_OPTIONS.find((p) => p.id === cap);
  if (!hit) return cap;
  return locale === 'zh' ? hit.zh : hit.en;
}

export function verificationTone(status: string | null | undefined) {
  if (status === 'verified') return 'ok' as const;
  if (status === 'theoretical') return 'brand' as const;
  if (status === 'risky') return 'warn' as const;
  if (status === 'incompatible') return 'danger' as const;
  return 'neutral' as const;
}

export function endpointTone(state: string) {
  if (state === 'warm') return 'ok' as const;
  if (state === 'hunting' || state === 'warming' || state === 'draining' || state === 'stopping') {
    return 'warn' as const;
  }
  if (state === 'error') return 'danger' as const;
  return 'neutral' as const;
}

export function parseKvCacheType(val: unknown): KvCacheType | null {
  if (val === 'f16' || val === 'q8_0' || val === 'q4_0') return val;
  return null;
}

export function formatShortFileName(path: string | null | undefined): string {
  if (!path) return '';
  const parts = path.split('/');
  return parts[parts.length - 1] || path;
}

export function getEffectiveMaxModelLen(ep: ModelEndpointRecord): number | null {
  const configured = ep.max_model_len ?? null;
  const activeAcc = ep.active_accelerator?.toUpperCase();
  const cfg = ep.engine_config as Record<string, unknown> | undefined;
  const tierCaps = cfg?.tier_max_model_lens;
  if (activeAcc && tierCaps && typeof tierCaps === 'object' && !Array.isArray(tierCaps)) {
    const cap = (tierCaps as Record<string, unknown>)[activeAcc];
    if (typeof cap === 'number' && Number.isFinite(cap) && cap > 0) {
      return configured !== null ? Math.min(configured, cap) : cap;
    }
  }
  return configured;
}

/**
 * Pick an initial compatible GPU hunting ladder given a multi-GPU preflight matrix.
 * Prefers cost-effective tiers for compact models (fits T4/L4) and high-VRAM tiers for large models.
 */
export function pickDefaultLadderFromMatrix(
  matrix: AcceleratorPreflightItem[],
  providerGpus: string[],
  supportsHighMem: boolean
): AcceleratorTierSpec[] {
  const advertised = providerGpus.map((g) => g.toUpperCase()).filter((g) => g !== 'CPU');
  const compatMap = new Map<string, AcceleratorPreflightItem>();
  for (const item of matrix) {
    compatMap.set(item.accelerator.toUpperCase(), item);
  }
  const usableGpus = advertised.filter((g) => {
    const item = compatMap.get(g);
    return item ? item.status !== 'incompatible' : true;
  });
  if (usableGpus.length === 0) return [];

  // Small model that fits comfortably on T4: default L4 -> T4 (or T4 if only T4 exists)
  const t4Item = compatMap.get('T4');
  if (t4Item && t4Item.status === 'compatible') {
    const out: AcceleratorTierSpec[] = [];
    if (usableGpus.includes('L4')) out.push({ accelerator: 'L4', high_mem: false });
    if (usableGpus.includes('T4')) out.push({ accelerator: 'T4', high_mem: false });
    if (out.length > 0) return out;
  }

  // Larger model: rank flagship-to-mid tiers that fit
  const order = ['G4', 'H100', 'A100', 'L4', 'T4', ...usableGpus];
  const seen = new Set<string>();
  const out: AcceleratorTierSpec[] = [];
  for (const gpu of order) {
    if (seen.has(gpu) || !usableGpus.includes(gpu)) continue;
    seen.add(gpu);
    out.push({
      accelerator: gpu,
      high_mem: supportsHighMem && ['G4', 'H100'].includes(gpu),
    });
    if (out.length >= 4) break;
  }
  return out;
}

export function buildIntegrationCode(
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
  const modeHint = formatUnifiedSleepShort(ep, locale);

  if (lang === 'plugin' && ep.capability === 'llm') {
    return locale === 'zh'
      ? `# 沉浸式翻译 / Bob / Pot / OpenAI 兼容客户端配置
# 运行策略：${modeHint} (${ep.accelerator})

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
# Policy: ${modeHint} (${ep.accelerator})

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

# ${modeHint} (${ep.accelerator})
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

# Cohere /rerank compatible · ${modeHint} (${ep.accelerator})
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

# OpenAI Chat compatible · ${modeHint} (${ep.accelerator})
client = OpenAI(
  base_url="${baseUrl}",
  api_key="gb_live_YOUR_SCOPED_KEY",
)

res = client.chat.completions.create(
  model="${ep.model_name}",
  messages=[
    {"role": "system", "content": "You are a precise technical translator."},
    {"role": "user", "content": "Translate to Chinese: GPU hunting eliminates cold-start guesswork."},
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

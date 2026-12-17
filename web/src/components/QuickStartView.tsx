import {
  ArrowLeft,
  ArrowRight,
  ArrowsClockwise,
  CaretDown,
  ChartBar,
  Check,
  CheckCircle,
  Copy,
  Cpu,
  Cube,
  Database,
  Eye,
  FileText,
  FilmStrip,
  Image as ImageIcon,
  Lightning,
  MagnifyingGlass,
  MusicNote,
  Plus,
  Scales,
  TerminalWindow,
  Translate,
  Trash,
  UploadSimple,
  Waveform,
  WarningCircle,
  X,
} from '@phosphor-icons/react';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import type {
  AccountRecord,
  ApiClient,
  EstimateFitResponse,
  JobRecord,
  ModelPresetInfo,
  ProviderInfo,
  RuntimeRecord,
  TemplateInfo,
} from '../lib/api';
import { formatAccountBalance, resolveBillingUnit } from '../lib/billing';
import {
  copy,
  formatCleanupState,
  formatJobStatus,
  type Locale,
} from '../lib/i18n';
import {
  ModelBrandLogo,
  type ModelLogoKey,
  resolveLogoKeyForModelId,
} from './ModelBrandLogo';
import { LEDGER_PAGE_SIZES, Pagination, useClientPagination } from './ui/Pagination';
import {
  Badge,
  Button,
  Card,
  Stepper,
  statusToTone,
} from './ui/primitives';

interface RecipeCard {
  template: string;
  category: RecipeCategory;
  taskType: 'embedding' | 'rerank' | 'llm' | 'audio' | 'ocr';
  requiresInput: boolean;
  expectedInputName?: string;
  acceptedExtensions?: string[];
  formatHintZh?: string;
  formatHintEn?: string;
  defaultModel: string;
  defaultQuant: 'fp16' | 'bf16' | 'awq-4bit' | 'fp8';
  icon: React.ElementType;
  tags: string[];
  tagsEn?: string[];
  recommendedStarter?: boolean;
  titleZh: string;
  titleEn: string;
  descZh: string;
  descEn: string;
}

const WHISPER_PARAMS_B: Record<string, number> = {
  'large-v3-turbo': 0.8,
  'large-v3': 1.55,
  medium: 0.77,
  small: 0.24,
};

export interface EndpointPrefill {
  id: string;
  name: string;
  capability: 'embedding' | 'rerank' | 'llm';
  engine?: 'auto' | 'vllm' | 'llamacpp' | 'strata' | 'magnitude';
  model_name: string;
  quantization: string;
  accelerator: string;
  idle_ttl_seconds: number;
  max_daily_cu: number;
}

type ModelCategory =
  | 'llm'
  | 'rag'
  | 'translation'
  | 'ocr_vision'
  | 'realtime_omni'
  | 'image'
  | 'audio'
  | 'media';
type RecipeCategory = ModelCategory | 'diagnostic';

const CATEGORY_LABELS: Record<RecipeCategory | 'all', { zh: string; en: string }> = {
  all: { zh: '全部', en: 'All' },
  llm: { zh: '通用 Agent', en: 'LLM' },
  rag: { zh: '向量精排', en: 'RAG' },
  translation: { zh: '翻译', en: 'Translate' },
  ocr_vision: { zh: 'OCR 视觉', en: 'Vision' },
  realtime_omni: { zh: '实时多模态', en: 'Realtime Omni' },
  image: { zh: '设计生图', en: 'Image' },
  audio: { zh: '语音转写', en: 'Audio' },
  media: { zh: '音视频', en: 'Media' },
  diagnostic: { zh: '连通烟测', en: 'Smoke' },
};

const MODEL_CATEGORY_ORDER: Array<ModelCategory | 'all'> = [
  'all',
  'llm',
  'rag',
  'translation',
  'ocr_vision',
  'realtime_omni',
  'image',
  'audio',
  'media',
];

const RECIPE_CATEGORY_ORDER: Array<RecipeCategory | 'all'> = [
  'all',
  'rag',
  'llm',
  'translation',
  'ocr_vision',
  'realtime_omni',
  'image',
  'audio',
  'media',
  'diagnostic',
];

export const GPU_CU_PER_HOUR: Record<string, number> = {
  CPU: 0.1,
  T4: 1.96,
  L4: 4.82,
  G4: 10.5,
  A100: 11.77,
  H100: 22.0,
};

export function formatEst15MinCu(gpu: string): string {
  const rate = GPU_CU_PER_HOUR[gpu] ?? 4.82;
  const cu15 = (rate * 15) / 60;
  return cu15 < 0.1 ? `~${cu15.toFixed(2)} CU/15m` : `~${cu15.toFixed(1)} CU/15m`;
}

export interface CatalogModelCard {
  id: string;
  shortName: string;
  vendor: string;
  released: string;
  logoKey: ModelLogoKey;
  category: ModelCategory;
  paramsLabel: string;
  defaultQuant: 'fp16' | 'bf16' | 'awq-4bit' | 'fp8';
  preferredGpu: 'T4' | 'L4' | 'A100' | 'G4';
  t4Fit: boolean;
  gpuRating: string;
  licenseNote?: string;
  licenseWarn?: boolean;
  template: string;
  endpointCap?: 'embedding' | 'rerank' | 'llm';
  endpointEngine?: 'auto' | 'vllm' | 'strata' | 'magnitude';
  endpointSlug?: string;
  descZh: string;
  descEn: string;
}

export const FULL_MODEL_CATALOG: CatalogModelCard[] = [
  // --- Featured Multimodal / RAG / Translation / Top T4-L4 Picks ---
  {
    id: 'google/embeddinggemma-2',
    shortName: 'EmbeddingGemma 2',
    vendor: 'Google DeepMind',
    released: '2026-10',
    logoKey: 'gemma',
    category: 'rag',
    paramsLabel: '740M · FP16 ~1.5GB',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4 ★★★★★',
    template: 'embedding-batch',
    endpointCap: 'embedding',
    endpointSlug: 'ep-embeddinggemma-2',
    descZh: '多模态统一向量空间（文本/图/音/视，768 维支持截断），T4 首选。',
    descEn: '740M multimodal unified vector space (768d); #1 pick for T4.',
  },
  {
    id: 'tencent/Hy-MT3-7B',
    shortName: 'Hy-MT3-7B',
    vendor: 'Tencent Hunyuan',
    released: '2026-11',
    logoKey: 'hunyuan',
    category: 'translation',
    paramsLabel: '7B · BF16 ~15GB (需 L4)',
    defaultQuant: 'bf16',
    preferredGpu: 'L4',
    t4Fit: false,
    gpuRating: 'L4 ★★★★★',
    template: 'translation-batch',
    endpointCap: 'llm',
    endpointSlug: 'ep-hy-mt3-7b',
    descZh: '第三代混元专业翻译模型，英文技术文档批量翻中/德/韩/西语首选。',
    descEn: 'Specialized multilingual document translator preserving Markdown & terms.',
  },
  {
    id: 'LiquidAI/LFM3-1.7B',
    shortName: 'LFM3-1.7B',
    vendor: 'Liquid AI',
    released: '2026-10',
    logoKey: 'liquid',
    category: 'llm',
    paramsLabel: '1.73B · FP16 ~3.5GB',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4 ★★★★★',
    template: 'llm-batch-inference',
    endpointCap: 'llm',
    endpointSlug: 'ep-lfm3-1-7b',
    descZh: '256K 上下文轻量 Agent、工具调用与结构化高吞吐输出，T4 极速运行。',
    descEn: 'Ultra-fast 1.73B (256K ctx) model for lightweight agents & tool calling.',
  },
  {
    id: 'Qwen/Qwen3.5-4B',
    shortName: 'Qwen3.5-4B',
    vendor: 'Alibaba Qwen',
    released: '2026',
    logoKey: 'qwen',
    category: 'llm',
    paramsLabel: '4B · FP16 ~8GB',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'llm-batch-inference',
    endpointCap: 'llm',
    endpointSlug: 'ep-qwen35-4b',
    descZh: '混合线性注意力 + 原生多模态，覆盖 200+ 语种的 T4 甜点主力。',
    descEn: 'Hybrid linear-attention multimodal 4B supporting 200+ languages on T4.',
  },
  {
    id: 'google/gemma-4-E4B-it',
    shortName: 'Gemma 4 E4B',
    vendor: 'Google DeepMind',
    released: '2026',
    logoKey: 'gemma',
    category: 'llm',
    paramsLabel: '8B · BF16 ~16GB (需 L4)',
    defaultQuant: 'bf16',
    preferredGpu: 'L4',
    t4Fit: false,
    gpuRating: 'L4 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'llm-batch-inference',
    endpointCap: 'llm',
    endpointSlug: 'ep-gemma4-e4b',
    descZh: '端侧文本/视觉/音频全模态指令模型，Apache 2.0 许可商用友好。',
    descEn: 'Edge multimodal (text, vision, audio) Gemma 4 model under Apache 2.0.',
  },
  {
    id: 'microsoft/Phi-4-mini-instruct',
    shortName: 'Phi-4-mini',
    vendor: 'Microsoft',
    released: '2026',
    logoKey: 'microsoft',
    category: 'llm',
    paramsLabel: '3.8B · FP16 ~7.6GB',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4 ★★★★★',
    licenseNote: 'MIT',
    template: 'llm-batch-inference',
    endpointCap: 'llm',
    endpointSlug: 'ep-phi4-mini',
    descZh: '128K 上下文 MIT 许可小钢炮，数学、逻辑推理与代码生成表现突出。',
    descEn: '3.8B MIT 128K compact powerhouse excelling at math, logic & code.',
  },
  {
    id: 'HuggingFaceTB/SmolLM3-3B',
    shortName: 'SmolLM3-3B',
    vendor: 'HuggingFaceTB',
    released: '2026',
    logoKey: 'smollm',
    category: 'llm',
    paramsLabel: '3B · FP16 ~6GB',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'llm-batch-inference',
    endpointCap: 'llm',
    endpointSlug: 'ep-smollm3-3b',
    descZh: '128K 上下文支持思考/无思考双模式切换，全透明训练的轻量主力。',
    descEn: '3B 128K open model with toggleable think / no-think dual reasoning mode.',
  },
  {
    id: 'openbmb/MiniCPM5-2B',
    shortName: 'MiniCPM5-2B',
    vendor: 'OpenBMB',
    released: '2026-09',
    logoKey: 'openbmb',
    category: 'llm',
    paramsLabel: '2.52B · FP16 ~5GB',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4 ★★★★★',
    template: 'llm-batch-inference',
    endpointCap: 'llm',
    endpointSlug: 'ep-minicpm5-2b',
    descZh: '适合中文内容分类、摘要、信息提取与多模型同卡共存的轻量主力。',
    descEn: '2.52B model tailored for Chinese summarization, tagging & extraction.',
  },
  {
    id: 'ibm-granite/granite-4.2-3b',
    shortName: 'Granite 4.2 3B',
    vendor: 'IBM Granite',
    released: '2026-08',
    logoKey: 'ibm',
    category: 'llm',
    paramsLabel: '3B · FP16 ~6GB',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'llm-batch-inference',
    endpointCap: 'llm',
    endpointSlug: 'ep-granite42-3b',
    descZh: '企业级轻量函数调用与结构化 JSON 提取，T4 单卡高吞吐低延迟。',
    descEn: 'Compact Apache 2.0 enterprise tool-calling & structured JSON extractor.',
  },
  {
    id: 'ibm-granite/granite-4.2-8b',
    shortName: 'Granite 4.2 8B',
    vendor: 'IBM Granite',
    released: '2026-08',
    logoKey: 'ibm',
    category: 'llm',
    paramsLabel: '8.8B · BF16 ~17GB (需 L4)',
    defaultQuant: 'bf16',
    preferredGpu: 'L4',
    t4Fit: false,
    gpuRating: 'L4 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'llm-batch-inference',
    endpointCap: 'llm',
    endpointSlug: 'ep-granite42-8b',
    descZh: '内置 <think> 推理与企业级工具调用能力，Apache 2.0 商用无忧。',
    descEn: 'Enterprise 8B agent with native <think> reasoning under Apache 2.0.',
  },
  {
    id: 'mistralai/Ministral-3-8B-Instruct-2512',
    shortName: 'Ministral 3 8B',
    vendor: 'Mistral AI',
    released: '2026',
    logoKey: 'mistral',
    category: 'llm',
    paramsLabel: '8.9B · FP8 ~10GB (需 L4)',
    defaultQuant: 'fp8',
    preferredGpu: 'L4',
    t4Fit: false,
    gpuRating: 'L4 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'llm-batch-inference',
    endpointCap: 'llm',
    endpointSlug: 'ep-ministral3-8b',
    descZh: '原生视觉理解 + 超低延迟响应，欧洲多语种与代码任务均衡之选。',
    descEn: 'Low-latency 8B Apache 2.0 instruct model with native vision support.',
  },
  {
    id: 'sensenova/SenseNova-Loop-9B',
    shortName: 'SenseNova-Loop-9B',
    vendor: 'SenseTime',
    released: '2026-11',
    logoKey: 'sensenova',
    category: 'llm',
    paramsLabel: '9.7B · BF16 ~19GB (需 L4)',
    defaultQuant: 'bf16',
    preferredGpu: 'L4',
    t4Fit: false,
    gpuRating: 'L4 ★★★★★',
    template: 'llm-batch-inference',
    endpointCap: 'llm',
    endpointSlug: 'ep-sensenova-9b',
    descZh: '循环复用层架构，9B 权重等效 14.6B 能力，支持中英文、视觉与 Agent。',
    descEn: 'Looped-layer 9B (14.6B equiv) with bilingual, vision & agent strengths.',
  },
  {
    id: 'Qwen/Qwen3.5-9B',
    shortName: 'Qwen3.5-9B',
    vendor: 'Alibaba Qwen',
    released: '2026',
    logoKey: 'qwen',
    category: 'llm',
    paramsLabel: '9.6B · BF16 ~19GB (需 L4)',
    defaultQuant: 'bf16',
    preferredGpu: 'L4',
    t4Fit: false,
    gpuRating: 'L4 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'llm-batch-inference',
    endpointCap: 'llm',
    endpointSlug: 'ep-qwen35-9b',
    descZh: '200+ 语种多模态通用主力，兼顾中英文长文写作、推理与 Agent 调度。',
    descEn: 'Multimodal 9B workhorse across 200+ languages for general & agent tasks.',
  },
  {
    id: 'google/gemma-4-12B-it',
    shortName: 'Gemma 4 12B',
    vendor: 'Google DeepMind',
    released: '2026-06',
    logoKey: 'gemma',
    category: 'llm',
    paramsLabel: '12B · BF16 ~24GB (需 A100)',
    defaultQuant: 'bf16',
    preferredGpu: 'A100',
    t4Fit: false,
    gpuRating: 'A100 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'llm-batch-inference',
    endpointCap: 'llm',
    endpointSlug: 'ep-gemma4-12b',
    descZh: '全能文本/视觉/音频 12B 主力模型，Q4 精度在 T4/L4 上均衡流畅。',
    descEn: 'All-round 12B text, vision & audio powerhouse running cleanly on T4/L4.',
  },
  {
    id: 'mistralai/Ministral-3-14B-Instruct',
    shortName: 'Ministral 3 14B',
    vendor: 'Mistral AI',
    released: '2026',
    logoKey: 'mistral',
    category: 'llm',
    paramsLabel: '14B · BF16 ~28GB (需 A100)',
    defaultQuant: 'bf16',
    preferredGpu: 'A100',
    t4Fit: false,
    gpuRating: 'A100 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'llm-batch-inference',
    endpointCap: 'llm',
    endpointSlug: 'ep-ministral3-14b',
    descZh: '14B 高能力推理与视觉指令模型，单张 L4 24GB 可留足长上下文余量。',
    descEn: '14B Apache 2.0 reasoning & vision model with generous headroom on L4.',
  },
  {
    id: 'Qwen/Qwen3.8-27B',
    shortName: 'Qwen3.8-27B',
    vendor: 'Alibaba Qwen',
    released: '2026-08',
    logoKey: 'qwen',
    category: 'llm',
    paramsLabel: '27B · Q4 ~17GB',
    defaultQuant: 'awq-4bit',
    preferredGpu: 'L4',
    t4Fit: false,
    gpuRating: 'L4 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'llm-batch-inference',
    endpointCap: 'llm',
    endpointSlug: 'ep-qwen38-27b',
    descZh: '单张 L4 24GB 可尝试的高能力推理、代码分析与工具调用旗舰模型。',
    descEn: 'Flagship single-L4 27B model for complex reasoning & code analysis.',
  },
  {
    id: 'strata-engine/Qwen4-35B-A3B-Strata',
    shortName: 'Qwen4-35B-A3B (Strata)',
    vendor: 'Alibaba Qwen · Strata/Magnitude',
    released: '2026-12',
    logoKey: 'qwen',
    category: 'llm',
    paramsLabel: '35B-A3B · 22.6GB Tiered (L4)',
    defaultQuant: 'bf16',
    preferredGpu: 'L4',
    t4Fit: false,
    gpuRating: 'L4 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'moe-tiered-inference',
    endpointCap: 'llm',
    endpointEngine: 'strata',
    endpointSlug: 'ep-qwen4-35b-strata',
    descZh: 'Strata / Magnitude 三级卸载（Engram 表放内存 0 显存）：Balanced 22.6GB 畅跑 L4（96.8% 一致），Compact 11.5GB 兼容 T4。',
    descEn: 'Tiered VRAM+RAM offload via Strata/Magnitude (0-VRAM Engram table): Balanced 22.6GB on L4, Compact 11.5GB on T4.',
  },
  {
    id: 'Nanbeige/Nanbeige4.3-3B',
    shortName: 'Nanbeige4.3-3B',
    vendor: 'Nanbeige',
    released: '2026-12',
    logoKey: 'nanbeige',
    category: 'llm',
    paramsLabel: '4.17B · FP16 ~7.8GB',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'llm-batch-inference',
    endpointCap: 'llm',
    endpointSlug: 'ep-nanbeige43-3b',
    descZh: '2026-12 Hugging Face 文本榜登顶黑马，4.17B 轻量推理与中英指令强项。',
    descEn: 'Dec 2026 HF text-gen trending #1 compact 4.17B Apache 2.0 reasoning model.',
  },
  {
    id: 'openbmb/MiniCPM5-15B-A2.5B',
    shortName: 'MiniCPM5-15B-A2.5B',
    vendor: 'OpenBMB',
    released: '2026-11',
    logoKey: 'openbmb',
    category: 'llm',
    paramsLabel: '15B-A2.5B MoE · BF16 ~30GB (需 A100)',
    defaultQuant: 'bf16',
    preferredGpu: 'A100',
    t4Fit: false,
    gpuRating: 'A100 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'llm-batch-inference',
    endpointCap: 'llm',
    endpointSlug: 'ep-minicpm5-15b',
    descZh: '稀疏 MoE 架构仅激活 2.5B 参数，兼顾 15B 知识容量与极速吞吐。',
    descEn: 'Sparse 15B MoE activating only 2.5B per token; high throughput on T4/L4.',
  },
  {
    id: 'thinkingmachines/Inkling-2-Mini',
    shortName: 'Inkling-2-Mini',
    vendor: 'Thinking Machines',
    released: '2026-11',
    logoKey: 'thinkingmachines',
    category: 'llm',
    paramsLabel: '26.4B · Q4 ~15GB',
    defaultQuant: 'awq-4bit',
    preferredGpu: 'L4',
    t4Fit: false,
    gpuRating: 'L4 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'llm-batch-inference',
    endpointCap: 'llm',
    endpointSlug: 'ep-inkling2-mini',
    descZh: 'Thinking Machines Labs 爆款多模态推理小旗舰（4,300+ Likes），L4 单卡畅跑。',
    descEn: 'Thinking Machines 26.4B Apache 2.0 vision-reasoning flagship for single L4.',
  },
  // --- Burst Flagship LLMs (A100 40GB / G4 96GB On-Demand) ---
  {
    id: 'google/gemma-4-31B-it',
    shortName: 'Gemma 4 31B',
    vendor: 'Google DeepMind',
    released: '2026-03',
    logoKey: 'gemma',
    category: 'llm',
    paramsLabel: '31.3B · Q4 ~19GB · A100',
    defaultQuant: 'awq-4bit',
    preferredGpu: 'A100',
    t4Fit: false,
    gpuRating: 'A100 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'llm-batch-inference',
    endpointCap: 'llm',
    endpointSlug: 'ep-gemma4-31b',
    descZh: 'Google 31B 开源多模态旗舰（4,480+ Likes），A100 按需拉起跑完释放仅耗约 2.9 CU/15m。',
    descEn: 'Google 31.3B Apache 2.0 multimodal flagship for on-demand A100 burst runs.',
  },
  {
    id: 'google/gemma-4-26B-A4B-it',
    shortName: 'Gemma 4 26B-A4B',
    vendor: 'Google DeepMind',
    released: '2026-03',
    logoKey: 'gemma',
    category: 'llm',
    paramsLabel: '25.8B MoE (4B active) · Q4 ~15GB',
    defaultQuant: 'awq-4bit',
    preferredGpu: 'L4',
    t4Fit: false,
    gpuRating: 'L4/A100 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'llm-batch-inference',
    endpointCap: 'llm',
    endpointSlug: 'ep-gemma4-26b-moe',
    descZh: '4B 稀疏激活 MoE，L4 跑 Q4 或 G4 跑满血 BF16 均极具性价比。',
    descEn: 'Sparse 25.8B MoE (4B active) running fast on L4 Q4 or full BF16 on G4 96GB.',
  },
  {
    id: 'zai-org/GLM-4.7-Flash',
    shortName: 'GLM-4.7-Flash',
    vendor: 'Zhipu AI (GLM)',
    released: '2026-01',
    logoKey: 'zhipu',
    category: 'llm',
    paramsLabel: '31.2B · Q4 ~18GB · A100',
    defaultQuant: 'awq-4bit',
    preferredGpu: 'A100',
    t4Fit: false,
    gpuRating: 'A100 ★★★★★',
    licenseNote: 'MIT',
    template: 'llm-batch-inference',
    endpointCap: 'llm',
    endpointSlug: 'ep-glm47-flash',
    descZh: '智谱 31.2B MIT 商用推理与中文长文批处理主力，A100 突发按需极省心。',
    descEn: 'Zhipu 31.2B MIT reasoning & Chinese long-context burst powerhouse on A100.',
  },
  {
    id: 'openai/gpt-oss-20b',
    shortName: 'gpt-oss-20b',
    vendor: 'OpenAI Open',
    released: '2025-08',
    logoKey: 'openai',
    category: 'llm',
    paramsLabel: '20.9B · Q4 ~14GB / BF16 38GB',
    defaultQuant: 'awq-4bit',
    preferredGpu: 'L4',
    t4Fit: false,
    gpuRating: 'L4/A100 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'llm-batch-inference',
    endpointCap: 'llm',
    endpointSlug: 'ep-gpt-oss-20b',
    descZh: 'OpenAI 官方开源 20B（5,300+ Likes），L4 跑 4-bit 或 A100 40GB 跑原生满血。',
    descEn: 'OpenAI 20.9B Apache 2.0 open model running Q4 on L4 or full BF16 on A100.',
  },
  {
    id: 'openai/gpt-oss-120b',
    shortName: 'gpt-oss-120b',
    vendor: 'OpenAI Open',
    released: '2025-08',
    logoKey: 'openai',
    category: 'llm',
    paramsLabel: '116.8B MoE · MXFP4 ~62GB · G4',
    defaultQuant: 'awq-4bit',
    preferredGpu: 'G4',
    t4Fit: false,
    gpuRating: 'G4 96GB ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'llm-batch-inference',
    endpointCap: 'llm',
    endpointSlug: 'ep-gpt-oss-120b',
    descZh: '单张 Colab G4 96GB 突发直跑 120B OpenAI 开源旗舰，15 分钟仅约 2.6 CU！',
    descEn: 'Run OpenAI 120B Apache 2.0 MoE on a single Colab G4 96GB (~2.6 CU/15m).',
  },
  // --- Remaining RAG: Embedding & Rerank ---
  {
    id: 'mistralai/Mistral-Multimodal-Embed-1B',
    shortName: 'Mistral Multimodal Embed',
    vendor: 'Mistral AI',
    released: '2026-11',
    logoKey: 'mistral',
    category: 'rag',
    paramsLabel: '1.24B · FP16 ~2.5GB',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'embedding-batch',
    endpointCap: 'embedding',
    endpointSlug: 'ep-mistral-mm-embed',
    descZh: '2026-11 HF 向量榜热门第 2，图文多模态检索与文档理解极省显存。',
    descEn: 'Nov 2026 1.24B Apache 2.0 multimodal embedding (#2 HF trending) on T4.',
  },
  {
    id: 'perplexity-ai/pplx-embed-v2-late-0.6b',
    shortName: 'pplx-embed-v2-late',
    vendor: 'Perplexity AI',
    released: '2026-10',
    logoKey: 'perplexity',
    category: 'rag',
    paramsLabel: '0.6B · FP16 ~1.2GB',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4 ★★★★★',
    template: 'embedding-batch',
    endpointCap: 'embedding',
    endpointSlug: 'ep-pplx-embed-06b',
    descZh: 'Perplexity Late-Interaction 向量模型，0.6B 兼顾长文档细粒度检索精度。',
    descEn: '0.6B Late-Interaction embedding model for fine-grained document search.',
  },
  {
    id: 'Qwen/Qwen3-Embedding-4B',
    shortName: 'Qwen3-Embedding-4B',
    vendor: 'Alibaba Qwen',
    released: '2026',
    logoKey: 'qwen',
    category: 'rag',
    paramsLabel: '4B · FP16 ~8GB',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4/L4 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'embedding-batch',
    endpointCap: 'embedding',
    endpointSlug: 'ep-qwen3-embed-4b',
    descZh: '32K 超长上下文与 MTEB 顶级精度，适合长篇技术文档库向量构建。',
    descEn: '32K-context 4B embedding achieving top MTEB accuracy for technical docs.',
  },
  {
    id: 'BAAI/bge-m3',
    shortName: 'BGE-M3',
    vendor: 'BAAI',
    released: 'Baseline',
    logoKey: 'baai',
    category: 'rag',
    paramsLabel: '0.57B · FP16 ~1.2GB',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4 ★★★★★',
    licenseNote: 'MIT',
    template: 'embedding-batch',
    endpointCap: 'embedding',
    endpointSlug: 'ep-bge-m3',
    descZh: '百语种稠密+稀疏混合检索经典基线，MIT 许可零商用顾虑。',
    descEn: 'Battle-tested 100+ language dense/sparse retrieval baseline under MIT.',
  },
  {
    id: 'jinaai/jina-reranker-v3.5',
    shortName: 'Jina Reranker v3.5',
    vendor: 'Jina AI',
    released: '2026-07',
    logoKey: 'jina',
    category: 'rag',
    paramsLabel: '0.6B · FP16 ~1.2GB',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4 ★★★★★',
    licenseNote: 'CC BY-NC 4.0',
    licenseWarn: true,
    template: 'rerank-batch',
    endpointCap: 'rerank',
    endpointSlug: 'ep-jina-rerank-35',
    descZh: '超低显存 Listwise 搜索精排，极适合与 EmbeddingGemma 2 同卡共存。',
    descEn: 'Ultra-compact 0.6B listwise reranker; pairs effortlessly with Gemma 2.',
  },
  {
    id: 'BAAI/bge-reranker-v2-m3',
    shortName: 'BGE Reranker v2 M3',
    vendor: 'BAAI',
    released: 'Baseline',
    logoKey: 'baai',
    category: 'rag',
    paramsLabel: '0.57B · FP16 ~1.2GB',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'rerank-batch',
    endpointCap: 'rerank',
    endpointSlug: 'ep-bge-rerank-v2',
    descZh: '商用无忧的多语言 Cross-Encoder 搜索精排基线，T4 单卡高吞吐。',
    descEn: 'Commercial-safe Apache 2.0 multilingual cross-encoder reranker on T4.',
  },
  // --- Remaining Translation ---
  {
    id: 'tencent/Hy-MT3-1.8B',
    shortName: 'Hy-MT3-1.8B',
    vendor: 'Tencent Hunyuan',
    released: '2026-11',
    logoKey: 'hunyuan',
    category: 'translation',
    paramsLabel: '1.8B · FP16 ~3.6GB',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4 ★★★★★',
    template: 'translation-batch',
    endpointCap: 'llm',
    endpointSlug: 'ep-hy-mt3-1-8b',
    descZh: '超轻量混元多语言翻译，T4 极速低成本，适合短文本与站群大批量处理。',
    descEn: 'Ultra-fast 1.8B translator on T4 for low-cost high-volume localization.',
  },
  // --- OCR, Vision, Design Image & Audio ---
  {
    id: 'jinaai/jina-ocr-v1',
    shortName: 'jina-ocr-v1',
    vendor: 'Jina AI',
    released: '2026-09',
    logoKey: 'jina',
    category: 'ocr_vision',
    paramsLabel: '3.4B-A0.57B · BF16 ~6.8GB',
    defaultQuant: 'bf16',
    preferredGpu: 'L4',
    t4Fit: true,
    gpuRating: 'T4 ★★★★ · L4 ★★★★★',
    template: 'ocr-pdf-parsing',
    descZh: 'MoE 架构高速 PDF/Markdown 文档解析，L4 实测最高 185 tok/s。',
    descEn: 'High-speed MoE PDF & Markdown parser (up to 185 tok/s on L4).',
  },
  {
    id: 'zai-org/GLM-OCR',
    shortName: 'GLM-OCR',
    vendor: 'Zhipu AI (GLM)',
    released: '2026-01',
    logoKey: 'zhipu',
    category: 'ocr_vision',
    paramsLabel: '1.33B · FP16 ~2.7GB',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4 ★★★★★',
    licenseNote: 'MIT',
    template: 'ocr-pdf-parsing',
    descZh: '智谱 1.33B 超轻量高精度文档 OCR 爆款（2,200+ Likes），T4 极速低 CU。',
    descEn: 'Ultra-compact 1.33B MIT document OCR favorite running super fast on T4.',
  },
  {
    id: 'deepseek-ai/DeepSeek-OCR-2',
    shortName: 'DeepSeek-OCR-2',
    vendor: 'DeepSeek',
    released: '2026-01',
    logoKey: 'deepseek',
    category: 'ocr_vision',
    paramsLabel: '3.39B · FP16 ~6.8GB',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4/L4 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'ocr-pdf-parsing',
    descZh: 'DeepSeek 新一代文档/表格/公式/多栏复杂版面解析模型，Apache 2.0 商用无忧。',
    descEn: 'DeepSeek 3.39B Apache 2.0 OCR excelling at tables, math formulas & layouts.',
  },
  {
    id: 'LiquidAI/LFM3-VL-2B',
    shortName: 'LFM3-VL-2B',
    vendor: 'Liquid AI',
    released: '2026-10',
    logoKey: 'liquid',
    category: 'ocr_vision',
    paramsLabel: '2B · FP16 ~4GB',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4 ★★★★★',
    template: 'llm-batch-inference',
    endpointCap: 'llm',
    endpointSlug: 'ep-lfm3-vl-2b',
    descZh: '超轻量 2B 视觉语言模型，适合批量图片打标、截图理解与商品图解析。',
    descEn: 'Compact 2B vision-language model for high-throughput image parsing on T4.',
  },
  {
    id: 'allenai/Molmo-3-4B',
    shortName: 'Molmo 3 4B',
    vendor: 'AllenAI (AI2)',
    released: '2026-12',
    logoKey: 'ai2',
    category: 'ocr_vision',
    paramsLabel: '4B · FP16 ~8GB',
    defaultQuant: 'fp16',
    preferredGpu: 'L4',
    t4Fit: true,
    gpuRating: 'T4 ★★★★ · L4 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'llm-batch-inference',
    endpointCap: 'llm',
    endpointSlug: 'ep-molmo3-4b',
    descZh: '新一代开源多模态视觉与空间定位理解模型，T4/L4 均可流畅运行。',
    descEn: 'Open vision & spatial reasoning 4B model running smoothly on T4/L4.',
  },
  {
    id: 'allenai/Molmo-3-8B',
    shortName: 'Molmo 3 8B',
    vendor: 'AllenAI (AI2)',
    released: '2026-12',
    logoKey: 'ai2',
    category: 'ocr_vision',
    paramsLabel: '8B · Q4 ~5GB',
    defaultQuant: 'awq-4bit',
    preferredGpu: 'L4',
    t4Fit: false,
    gpuRating: 'L4 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'llm-batch-inference',
    endpointCap: 'llm',
    endpointSlug: 'ep-molmo3-8b',
    descZh: '高精度视觉理解、图表问答与界面元素定位，L4 单卡视觉旗舰选择。',
    descEn: 'High-accuracy 8B multimodal grounding & chart understanding on L4.',
  },
  // --- Image Generation, Editing & Vector Design (10 models) ---
  {
    id: 'Qwen/Qwen-Image-2.1',
    shortName: 'Qwen-Image-2.1',
    vendor: 'Alibaba Qwen',
    released: '2026-09',
    logoKey: 'qwen',
    category: 'image',
    paramsLabel: '7.12B DiT · BF16 + Offload',
    defaultQuant: 'bf16',
    preferredGpu: 'L4',
    t4Fit: false,
    gpuRating: 'L4 ★★★★',
    licenseNote: 'Qwen Research',
    licenseWarn: true,
    template: 'image-design-gen',
    descZh: '文生图 + 多图编辑合一，中英文海报精准文字渲染与原生透明 RGBA 通道。',
    descEn: '7.12B unified T2I + multi-image editing with top bilingual text & native RGBA.',
  },
  {
    id: 'Qwen/Qwen-Image-2.1-Turbo',
    shortName: 'Qwen-Image-2.1-Turbo',
    vendor: 'Alibaba Qwen',
    released: '2026-10',
    logoKey: 'qwen',
    category: 'image',
    paramsLabel: '7.12B · 8-Step Fast',
    defaultQuant: 'fp16',
    preferredGpu: 'L4',
    t4Fit: true,
    gpuRating: 'T4 ★★★★ · L4 ★★★★★',
    licenseNote: 'Qwen Research',
    licenseWarn: true,
    template: 'image-design-gen',
    descZh: '8 步极速蒸馏版，保留 Qwen-Image 2.1 文字与多图编辑质量，批量出图提速 5×。',
    descEn: '8-step distilled Qwen-Image 2.1 checkpoint delivering ~5x faster batch output.',
  },
  {
    id: 'Tongyi-MAI/Z-Image-Turbo',
    shortName: 'Z-Image-Turbo',
    vendor: 'Tongyi-MAI',
    released: '2025-11',
    logoKey: 'qwen',
    category: 'image',
    paramsLabel: '6.15B · 8-Step · <16GB',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4/L4 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'image-design-gen',
    descZh: '8 步高美感单流 DiT（5,400+ Likes），<16GB 显存流畅运行，Apache 2.0 商用首选。',
    descEn: '6.15B 8-step S3-DiT fitting under 16GB VRAM with clean Apache 2.0 licensing.',
  },
  {
    id: 'black-forest-labs/FLUX.2-klein-4B',
    shortName: 'FLUX.2-klein-4B',
    vendor: 'Black Forest Labs',
    released: '2026-01',
    logoKey: 'flux',
    category: 'image',
    paramsLabel: '3.88B · 4-Step · ~13GB',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'image-design-gen',
    descZh: '免 Gated 直接下载的 4 步极速轻量 FLUX，Apache 2.0 许可商用零顾虑。',
    descEn: 'Ungated 3.88B 4-step FLUX.2 Klein model under permissive Apache 2.0 on T4.',
  },
  {
    id: 'black-forest-labs/flux-3-image-klein',
    shortName: 'FLUX.3 Image Klein',
    vendor: 'Black Forest Labs',
    released: '2026-10',
    logoKey: 'flux',
    category: 'image',
    paramsLabel: '5.55B · Multi-Ref/Layout',
    defaultQuant: 'bf16',
    preferredGpu: 'L4',
    t4Fit: true,
    gpuRating: 'T4 ★★★★ · L4 ★★★★★',
    licenseNote: 'Kommunity · Gated',
    licenseWarn: true,
    template: 'image-design-gen',
    descZh: '2026-10 最新 FLUX.3 轻量旗舰，支持多图参考编辑与边界框版面精确控制。',
    descEn: 'Oct 2026 5.55B FLUX.3 Klein supporting multi-reference editing & bbox layout.',
  },
  {
    id: 'HiDream-ai/HiDream-O1-Image',
    shortName: 'HiDream-O1-Image',
    vendor: 'HiDream-ai',
    released: '2026-05',
    logoKey: 'hidream',
    category: 'image',
    paramsLabel: '8.8B UiT · BF16 ~18GB',
    defaultQuant: 'bf16',
    preferredGpu: 'L4',
    t4Fit: false,
    gpuRating: 'L4 ★★★★★',
    licenseNote: 'MIT',
    template: 'image-design-gen',
    descZh: 'MIT 商用无忧的原生统一像素 Transformer，单模型搞定文生图、指令修图与主体一致。',
    descEn: '8.8B MIT unified T2I, instruction editing & subject consistency model on L4.',
  },
  {
    id: 'zai-org/GLM-Image',
    shortName: 'GLM-Image',
    vendor: 'Zhipu AI (GLM)',
    released: '2026-01',
    logoKey: 'zhipu',
    category: 'image',
    paramsLabel: '6.93B · BF16 + Offload',
    defaultQuant: 'bf16',
    preferredGpu: 'L4',
    t4Fit: false,
    gpuRating: 'L4 ★★★★',
    licenseNote: 'MIT',
    template: 'image-design-gen',
    descZh: '智谱 MIT 开源生图主力（1,099 Likes），中文提示词语义理解与画面质感俱佳。',
    descEn: 'Zhipu 6.93B MIT image generator with strong Chinese & English prompt fidelity.',
  },
  {
    id: 'inclusionAI/Ming-Image-0.2-Design',
    shortName: 'Ming-Image-0.2-Design',
    vendor: 'Ant inclusionAI',
    released: '2026-11',
    logoKey: 'ling',
    category: 'image',
    paramsLabel: '6B · BF16 + Offload',
    defaultQuant: 'bf16',
    preferredGpu: 'L4',
    t4Fit: false,
    gpuRating: 'L4 ★★★★',
    licenseNote: 'MIT',
    template: 'image-design-gen',
    descZh: '专注海报、UI 设计、PPT 视觉生成的开源设计模型，MIT 许可商用友好。',
    descEn: '6B MIT design generator tailored for posters, UI graphics, and slide visuals.',
  },
  {
    id: 'inclusionAI/Ming-Image-0.2-Design-Layer',
    shortName: 'Ming-Image-0.2-Layer',
    vendor: 'Ant inclusionAI',
    released: '2026-11',
    logoKey: 'ling',
    category: 'image',
    paramsLabel: '6B · RGBA Layer Split',
    defaultQuant: 'bf16',
    preferredGpu: 'L4',
    t4Fit: false,
    gpuRating: 'L4 ★★★★',
    licenseNote: 'MIT',
    template: 'image-design-gen',
    descZh: '将复杂海报、UI 稿与 2D 角色按遮挡顺序拆解为可独立编辑的透明 PNG 图层。',
    descEn: '6B MIT editable RGBA layer & 2D character decomposition for posters & UI.',
  },
  {
    id: 'baidu/Unlimited-SVG',
    shortName: 'Unlimited-SVG',
    vendor: 'Baidu',
    released: '2026-11',
    logoKey: 'baidu',
    category: 'image',
    paramsLabel: '3.34B · FP16 ~6.2GB',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4 ★★★★★',
    licenseNote: 'MIT',
    template: 'image-design-gen',
    descZh: '2026-11 爆火 3,250+ Likes！直接输出可无限缩放编辑的矢量 SVG 图标、配图与海报。',
    descEn: '3.34B MIT native vector SVG generator (3,250+ likes) for icons, UI & slides.',
  },
  // --- Burst Flagship Image Generation (A100 40GB / G4 96GB) ---
  {
    id: 'MiniMaxAI/MiniMax-H3-Image',
    shortName: 'MiniMax-H3-Image',
    vendor: 'MiniMax',
    released: '2026-11',
    logoKey: 'minimax',
    category: 'image',
    paramsLabel: '33B DiT · 6-Step 4K · ~62GB',
    defaultQuant: 'bf16',
    preferredGpu: 'G4',
    t4Fit: false,
    gpuRating: 'G4 96GB ★★★★★',
    licenseNote: 'MiniMax Custom',
    licenseWarn: true,
    template: 'image-design-gen',
    descZh: 'MiniMax 开源 6 步直出 4K 超清图与多图参考编辑，G4 96GB 突发按需极快。',
    descEn: 'MiniMax 6-step 4K image generator & multi-ref editor bursting on G4 96GB.',
  },
  {
    id: 'black-forest-labs/FLUX.2-dev',
    shortName: 'FLUX.2 [dev]',
    vendor: 'Black Forest Labs',
    released: '2025-11',
    logoKey: 'flux',
    category: 'image',
    paramsLabel: '32.2B · BF16 ~62GB (CPU Offload)',
    defaultQuant: 'bf16',
    preferredGpu: 'G4',
    t4Fit: false,
    gpuRating: 'G4/H100 ★★★★★',
    licenseNote: 'Non-Comm · Gated',
    licenseWarn: true,
    template: 'image-design-gen',
    descZh: 'FLUX 第二代 32B 写实与人物细节天花板，当前生图模板默认以 BF16 + CPU Offload 运行，推荐 G4 96GB / H100 / A100 80GB 突发满血出图。',
    descEn: '32.2B FLUX.2 dev photorealism flagship running in BF16 with CPU offload via the image template; recommended on G4 96GB / H100 / A100 80GB.',
  },
  {
    id: 'ideogram-ai/Ideogram-4.6-dev',
    shortName: 'Ideogram 4.6 dev',
    vendor: 'Ideogram AI',
    released: '2026-12',
    logoKey: 'ideogram',
    category: 'image',
    paramsLabel: '9.3B + Enc · ~33GB · A100',
    defaultQuant: 'bf16',
    preferredGpu: 'A100',
    t4Fit: false,
    gpuRating: 'A100 ★★★★★',
    licenseNote: 'Non-Comm · Gated',
    licenseWarn: true,
    template: 'image-design-gen',
    descZh: '2026-12 最新发布，平面海报排版与复杂文字渲染极强，A100 40GB 按需出图。',
    descEn: 'Dec 2026 Ideogram 4.6 dev typography & poster specialist on A100 40GB.',
  },
  {
    id: 'krea/Krea-2-Turbo',
    shortName: 'Krea 2 Turbo',
    vendor: 'Krea AI',
    released: '2026-06',
    logoKey: 'krea',
    category: 'image',
    paramsLabel: '12.8B · ~33GB · Turbo',
    defaultQuant: 'bf16',
    preferredGpu: 'A100',
    t4Fit: false,
    gpuRating: 'A100 ★★★★★',
    licenseNote: 'Non-Comm · Gated',
    licenseWarn: true,
    template: 'image-design-gen',
    descZh: '2,270+ Likes 写实美学极速 Turbo 旗舰，A100 40GB 15 分钟可批量产出高质感图集。',
    descEn: 'Fast aesthetic 12.8B Turbo generator ideal for 15-min A100 batch runs.',
  },
  // --- Music & Video Burst Creation (3 models) ---
  {
    id: 'MiniMaxAI/MiniMax-Music3',
    shortName: 'MiniMax-Music3',
    vendor: 'MiniMax',
    released: '2026-08',
    logoKey: 'minimax',
    category: 'media',
    paramsLabel: '~35GB Full Stack · Music+Vocals',
    defaultQuant: 'bf16',
    preferredGpu: 'A100',
    t4Fit: false,
    gpuRating: 'A100/G4 ★★★★★',
    licenseNote: 'MiniMax Custom',
    licenseWarn: true,
    template: 'music-gen-batch',
    descZh: 'MiniMax 开源完整编曲+自然人声音乐生成（1,565 Likes），A100/G4 按需批量作曲。',
    descEn: 'MiniMax open full-song & vocal music generator bursting on A100 / G4 96GB.',
  },
  {
    id: 'ACE-Music/Ace-Step1.5',
    shortName: 'ACE-Step 1.5',
    vendor: 'ACE-Music',
    released: '2026-01',
    logoKey: 'acemusic',
    category: 'media',
    paramsLabel: '3.5B · ~9.3GB · MIT',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4/L4 ★★★★★',
    licenseNote: 'MIT',
    template: 'music-gen-batch',
    descZh: 'MIT 商用无忧高速音乐生成（1,020+ Likes），T4/L4 低成本批量生成视频配乐。',
    descEn: 'Commercial-safe MIT fast AI music generator (~9.3GB) running on T4 or L4.',
  },
  {
    id: 'Wan-AI/Wan2.2-TI2V-5B',
    shortName: 'Wan2.2-TI2V-5B',
    vendor: 'Alibaba Wan-AI',
    released: '2025-07',
    logoKey: 'wanai',
    category: 'media',
    paramsLabel: '5B · ~18.6GB · T2V/I2V',
    defaultQuant: 'bf16',
    preferredGpu: 'A100',
    t4Fit: false,
    gpuRating: 'L4 ★★★★ · A100 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'video-gen-batch',
    descZh: '阿里通义万相 Apache 2.0 开源文生/图生视频模型，L4 可跑、A100 突发批量出片极快。',
    descEn: 'Apache 2.0 5B text & image-to-video model bursting cleanly on L4 or A100.',
  },
  // --- Audio ASR & TTS (5 models) ---
  {
    id: 'CohereLabs/cohere-transcribe-2.0',
    shortName: 'Cohere Transcribe 2.0',
    vendor: 'Cohere Labs',
    released: '2026-12',
    logoKey: 'cohere',
    category: 'audio',
    paramsLabel: '2.15B · FP16 ~4GB',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'whisper-transcription',
    descZh: '2026-12 最新开源 ASR，内置 10ms 词级时间戳对齐与 vLLM 高吞吐批量转写。',
    descEn: 'Dec 2026 2.15B Apache 2.0 ASR with 10ms word timestamps & high throughput.',
  },
  {
    id: 'Qwen/Qwen3-ASR-1.7B',
    shortName: 'Qwen3-ASR-1.7B',
    vendor: 'Alibaba Qwen',
    released: '2026-01',
    logoKey: 'qwen',
    category: 'audio',
    paramsLabel: '2.35B · FP16 ~4.4GB',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'whisper-transcription',
    descZh: '开源 ASR 榜首级中英/多语种及方言高精度识别，抗噪能力极强。',
    descEn: 'Leaderboard-top 1.7B Apache 2.0 multilingual & dialect speech recognition.',
  },
  {
    id: 'Systran/faster-whisper-large-v3',
    shortName: 'faster-whisper-large-v3',
    vendor: 'OpenAI Whisper',
    released: 'Baseline',
    logoKey: 'openai',
    category: 'audio',
    paramsLabel: '1.55B · FP16 ~3.5GB',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4 ★★★★★',
    licenseNote: 'MIT',
    template: 'whisper-transcription',
    descZh: '工业级 CTranslate2 高速语音识别，一键批量产出精确时间戳 SRT 字幕。',
    descEn: 'Industrial-grade CTranslate2 Whisper outputting timestamped SRT & JSONL.',
  },
  {
    id: 'Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice',
    shortName: 'Qwen3-TTS 1.7B',
    vendor: 'Alibaba Qwen',
    released: '2026-01',
    logoKey: 'qwen',
    category: 'audio',
    paramsLabel: '1.92B · FP16 ~4.2GB',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'tts-batch',
    descZh: '3 秒音色克隆与 10 语种自然语音合成（2,320+ Likes），T4 单卡批量配音。',
    descEn: '1.7B Apache 2.0 neural TTS with 3-sec voice cloning across 10+ languages.',
  },
  {
    id: 'hexgrad/Kokoro-82M',
    shortName: 'Kokoro-82M',
    vendor: 'hexgrad · Kokoro',
    released: 'Baseline',
    logoKey: 'kokoro',
    category: 'audio',
    paramsLabel: '82M · ~0.5GB · CPU/T4',
    defaultQuant: 'fp16',
    preferredGpu: 'T4',
    t4Fit: true,
    gpuRating: 'T4/CPU ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'tts-batch',
    descZh: '7,500+ Likes 超轻量高自然度 TTS，CPU 或 T4 上毫秒级批量产出 WAV 旁白。',
    descEn: 'Ultra-light 82M Apache 2.0 TTS (7,500+ likes) running in ms on T4 or CPU.',
  },
  // --- Real-Time Interactive & Omni-Modal Models (6 models) ---
  {
    id: 'jdopensource/JoyAI-VL-Interaction',
    shortName: 'JoyAI-VL-Interaction',
    vendor: 'JD Open Source',
    released: '2026-06',
    logoKey: 'joyai',
    category: 'realtime_omni',
    paramsLabel: '8B · FP8 ~12GB · vLLM',
    defaultQuant: 'fp8',
    preferredGpu: 'L4',
    t4Fit: true,
    gpuRating: 'T4 ★★★ · L4 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'omni-realtime-eval',
    descZh: '京东开源 8B 实时视觉交互模型（支持 vLLM 离线帧流评测与 vLLM-Omni 实时流式服务），每秒自主决策 Speak/Silence/Delegate（ASR/TTS 外置）。',
    descEn: 'JD 8B Apache 2.0 streaming vision model (vLLM offline frame eval & vLLM-Omni live serving) with per-second Speak/Silence/Delegate decisions.',
  },
  {
    id: 'openbmb/MiniCPM-o-4_5',
    shortName: 'MiniCPM-o 4.5',
    vendor: 'OpenBMB',
    released: '2026-02',
    logoKey: 'openbmb',
    category: 'realtime_omni',
    paramsLabel: '9B · BF16 ~25GB / GGUF ~12GB',
    defaultQuant: 'bf16',
    preferredGpu: 'A100',
    t4Fit: true,
    gpuRating: 'T4(GGUF) ★★★★ · L4/A100 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'omni-realtime-eval',
    descZh: '原生全双工实时音视频多模态（9B，Apache 2.0）。基础 BF16 权重建议 A100；量化版 openbmb/MiniCPM-o-4_5-gguf 可经 llama.cpp-omni 跑在 12GB 显卡或 Apple Silicon（需独立实时后端，不走批处理 vLLM）。',
    descEn: '9B Apache 2.0 native full-duplex audio/video omni model. Base BF16 repo targets A100; quantized -gguf runs on 12GB/Apple Silicon via llama.cpp-omni (requires external realtime runtime, not batch vLLM).',
  },
  {
    id: 'OpenMOSS-Team/MOSS-VL-Realtime',
    shortName: 'MOSS-VL-Realtime',
    vendor: 'OpenMOSS · Fudan',
    released: '2026-07',
    logoKey: 'openmoss',
    category: 'realtime_omni',
    paramsLabel: '11.3B · FP8 ~16GB · SGLang-Omni',
    defaultQuant: 'fp8',
    preferredGpu: 'L4',
    t4Fit: false,
    gpuRating: 'L4 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'omni-realtime-eval',
    descZh: '复旦 OpenMOSS 11B 实时视觉交互模型，支持自主沉默与动态纠错；需配合独立 SGLang-Omni 服务端及 -SGLANG 转换权重部署在单张 24GB L4（不走批处理 vLLM）。',
    descEn: 'OpenMOSS 11.3B Apache 2.0 streaming VLM with autonomous silence & live self-correction; deploy via dedicated SGLang-Omni + -SGLANG checkpoint on 24GB L4 (not batch vLLM).',
  },
  {
    id: 'inclusionAI/Realtime-Venus',
    shortName: 'Realtime-Venus',
    vendor: 'Ant inclusionAI × Tsinghua',
    released: '2026-09',
    logoKey: 'ling',
    category: 'realtime_omni',
    paramsLabel: '9B · BF16 ~25GB · A100',
    defaultQuant: 'bf16',
    preferredGpu: 'A100',
    t4Fit: false,
    gpuRating: 'A100 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'omni-realtime-eval',
    descZh: '蚂蚁 × 清华 9B 原生全双工实时音视频模型，支持 40K 长视频记忆与后台 Harness 异步任务委派；需独立全双工 Harness 部署在 A100 40GB（不走批处理 vLLM）。',
    descEn: 'Ant x Tsinghua 9B Apache 2.0 full-duplex omni model with 40K long-video memory & async Harness delegation; deploy via upstream full-duplex Harness on A100 40GB (not batch vLLM).',
  },
  {
    id: 'Gander-Omni/Gander',
    shortName: 'Gander',
    vendor: 'Gander-Omni',
    released: '2026-09',
    logoKey: 'gander',
    category: 'realtime_omni',
    paramsLabel: '9B-Class · Thinker/Talker/ASR',
    defaultQuant: 'bf16',
    preferredGpu: 'A100',
    t4Fit: false,
    gpuRating: 'A100/G4 ★★★★',
    licenseNote: 'Apache 2.0',
    template: 'omni-realtime-eval',
    descZh: '基于 MiniCPM-o 4.5 的大小脑双模型实时协作架构（Thinker/Talker/ASR 异步任务路由）；官方默认三卡，需独立 Omni-Interaction-Agent 运行时部署在 A100 / G4（不走批处理 vLLM）。',
    descEn: 'Brain+Cerebellum Thinker/Talker/ASR duplex agent built on MiniCPM-o 4.5; deploy via upstream Omni-Interaction-Agent runtime on A100/G4 (not batch vLLM).',
  },
  {
    id: 'Qwen/Qwen3-Omni-30B-A3B-Instruct',
    shortName: 'Qwen3-Omni-30B-A3B',
    vendor: 'Alibaba Qwen',
    released: '2025-09',
    logoKey: 'qwen',
    category: 'realtime_omni',
    paramsLabel: '30B-A3B MoE · FP8 ~44GB · G4',
    defaultQuant: 'fp8',
    preferredGpu: 'G4',
    t4Fit: false,
    gpuRating: 'G4/H100 ★★★★★',
    licenseNote: 'Apache 2.0',
    template: 'omni-realtime-eval',
    descZh: '通义 30B-A3B MoE 开源全模态模型（含视觉/音频塔约 35B），支持视频理解与原生语音输出；未量化原版权重建议在 G4 96GB 通过 vLLM >= 0.11 运行 FP8/BF16。',
    descEn: 'Alibaba 30B-A3B MoE (~35B w/ vision/audio towers) Apache 2.0 omni model; unquantized base checkpoint runs FP8/BF16 on G4 96GB via vLLM >= 0.11.',
  },
];

export const RECIPES: RecipeCard[] = [
  {
    template: 'embedding-benchmark',
    category: 'rag',
    taskType: 'embedding',
    requiresInput: false,
    defaultModel: 'google/embeddinggemma-2',
    defaultQuant: 'fp16',
    icon: ChartBar,
    tags: ['Zero-Input', 'EmbeddingGemma 2', 'T4'],
    recommendedStarter: true,
    titleZh: 'Embedding 吞吐与显存基准',
    titleEn: 'Embedding Benchmark',
    descZh: '无需准备数据文件，一键在远端 GPU 实测 EmbeddingGemma 2 吞吐量与显存占用。',
    descEn: 'Zero-input benchmark for EmbeddingGemma 2 throughput and VRAM footprint.',
  },
  {
    template: 'embedding-batch',
    category: 'rag',
    taskType: 'embedding',
    requiresInput: true,
    expectedInputName: 'input.jsonl',
    acceptedExtensions: ['.jsonl'],
    formatHintZh: 'UTF-8 JSONL，每行一个对象，如 {"id":"1","text":"示例文本"}',
    formatHintEn: 'UTF-8 JSONL, one JSON object per line e.g. {"id":"1","text":"sample"}',
    defaultModel: 'google/embeddinggemma-2',
    defaultQuant: 'fp16',
    icon: Database,
    tags: ['JSONL', '768d', 'T4'],
    titleZh: '知识库批量向量化',
    titleEn: 'Knowledge Base Embedding',
    descZh: '使用 EmbeddingGemma 2 将语料批量编码为多模态统一向量，支持断点分片。',
    descEn: 'Encode JSONL corpora into unified vectors with EmbeddingGemma 2 on T4.',
  },
  {
    template: 'translation-batch',
    category: 'translation',
    taskType: 'llm',
    requiresInput: true,
    expectedInputName: 'texts.jsonl',
    acceptedExtensions: ['.jsonl'],
    formatHintZh: 'UTF-8 JSONL，每行含 text 字段，如 {"id":"doc-1","text":"Linux epoll..."}',
    formatHintEn: 'UTF-8 JSONL with text field e.g. {"id":"doc-1","text":"Linux epoll..."}',
    defaultModel: 'tencent/Hy-MT3-7B',
    defaultQuant: 'awq-4bit',
    icon: Translate,
    tags: ['Hy-MT3-7B', '多语言站群', 'T4 / L4'],
    tagsEn: ['Hy-MT3-7B', 'Multilingual Docs', 'T4 / L4'],
    titleZh: '多语言文档批量翻译 (Hy-MT3)',
    titleEn: 'Multilingual Batch Translation',
    descZh: '基于腾讯混元 Hy-MT3 批量翻译英文技术文档为中/德/韩/西语，保留 Markdown 格式。',
    descEn: 'Batch translate technical Markdown docs with Tencent Hy-MT3-7B.',
  },
  {
    template: 'llm-batch-inference',
    category: 'llm',
    taskType: 'llm',
    requiresInput: true,
    expectedInputName: 'prompts.jsonl',
    acceptedExtensions: ['.jsonl'],
    formatHintZh: 'UTF-8 JSONL，每行含 prompt 字段，如 {"id":"1","prompt":"总结以下内容"}',
    formatHintEn: 'UTF-8 JSONL with a prompt field e.g. {"id":"1","prompt":"Summarize..."}',
    defaultModel: 'LiquidAI/LFM3-1.7B',
    defaultQuant: 'fp16',
    icon: Cpu,
    tags: ['vLLM', 'LFM3 / Qwen3.8', 'T4 / L4'],
    titleZh: '轻量 Agent 与大模型批处理',
    titleEn: 'Open LLM Batch Inference',
    descZh: '离线批量跑 LFM3-1.7B、SenseNova-Loop-9B 或 Qwen3.8-27B，完成后尝试自动释放 GPU。',
    descEn: 'Offline vLLM batch inference for LFM3, SenseNova-Loop, or Qwen3.8-27B.',
  },
  {
    template: 'omni-realtime-eval',
    category: 'realtime_omni',
    taskType: 'llm',
    requiresInput: true,
    expectedInputName: 'frames.jsonl',
    acceptedExtensions: ['.jsonl'],
    formatHintZh: 'UTF-8 JSONL，每行含 timestamp_sec / prompt（可选 transcript 与 image_b64），用于评测 Speak/Silence/Delegate',
    formatHintEn: 'UTF-8 JSONL with timestamp_sec & prompt (optional transcript / image_b64) for Speak/Silence/Delegate eval',
    defaultModel: 'jdopensource/JoyAI-VL-Interaction',
    defaultQuant: 'fp8',
    icon: Eye,
    tags: ['vLLM >= 0.11', 'JoyAI / Qwen3-Omni', '滑窗帧流评测', 'L4 / G4'],
    tagsEn: ['vLLM >= 0.11', 'JoyAI / Qwen3-Omni', 'Sliding-Window Eval', 'L4 / G4'],
    titleZh: '实时多模态滑窗帧流评测',
    titleEn: 'Realtime Omni Sliding-Window Eval',
    descZh: '按序回放屏幕帧与转写并保留滑动上下文，通过 vLLM (>=0.11) 评测 JoyAI-VL、Qwen3-Omni 的 Speak/Silence/Delegate 决策与延迟。',
    descEn: 'Sequentially replay frame/transcript streams with bounded sliding-window history via vLLM (>=0.11) to evaluate JoyAI-VL & Qwen3-Omni decisions.',
  },
  {
    template: 'ocr-pdf-parsing',
    category: 'ocr_vision',
    taskType: 'ocr',
    requiresInput: true,
    expectedInputName: 'input.pdf',
    acceptedExtensions: ['.pdf'],
    formatHintZh: '标准 .pdf 文档（扫描件或混合版面，单文件 ≤ 50 MB）',
    formatHintEn: 'Standard .pdf document (scanned or mixed layout, max 50 MB)',
    defaultModel: 'jinaai/jina-ocr-v1',
    defaultQuant: 'bf16',
    icon: FileText,
    tags: ['jina-ocr-v1', 'PyMuPDF', 'Markdown'],
    titleZh: '扫描 PDF 解析转 Markdown',
    titleEn: 'PDF OCR to Markdown',
    descZh: '批量渲染扫描版 PDF 页面并提取版面文字，输出结构化 Markdown 文档。',
    descEn: 'Render scanned PDFs and extract structured text into clean Markdown.',
  },
  {
    template: 'moe-tiered-inference',
    category: 'llm',
    taskType: 'llm',
    requiresInput: true,
    expectedInputName: 'prompts.jsonl',
    acceptedExtensions: ['.jsonl'],
    formatHintZh: 'UTF-8 JSONL，每行含 prompt 字段，通过 Strata / Magnitude 三级卸载跑大参数 MoE',
    formatHintEn: 'UTF-8 JSONL with prompt field; runs tiered VRAM+RAM MoE via Strata/Magnitude',
    defaultModel: 'strata-engine/Qwen4-35B-A3B-Strata',
    defaultQuant: 'bf16',
    icon: Lightning,
    tags: ['Strata / Magnitude', 'Qwen4-35B-A3B', 'L4 / T4'],
    titleZh: '大模型分级卸载推理 (Strata / Magnitude)',
    titleEn: 'Tiered MoE Inference (Strata / Magnitude)',
    descZh: '利用 GPU 显存 + 内存 + SSD 三级卸载，在单张 L4/T4 上运行 Qwen4-35B-A3B（Engram 查表 0 显存）。',
    descEn: 'Run Qwen4-35B-A3B on single L4/T4 using Strata or Magnitude VRAM+RAM offloading.',
  },
  {
    template: 'image-design-gen',
    category: 'image',
    taskType: 'ocr',
    requiresInput: true,
    expectedInputName: 'prompts.jsonl',
    acceptedExtensions: ['.jsonl'],
    formatHintZh: 'UTF-8 JSONL，每行含 prompt 字段，如 {"id":"poster-1","prompt":"Minimalist dark tech poster..."}',
    formatHintEn: 'UTF-8 JSONL with prompt field for batch design image generation',
    defaultModel: 'Tongyi-MAI/Z-Image-Turbo',
    defaultQuant: 'fp16',
    icon: ImageIcon,
    tags: ['Qwen-Image / Z-Image / FLUX / SVG', '海报/UI', 'T4 / L4'],
    tagsEn: ['Qwen-Image / Z-Image / FLUX / SVG', 'Poster / UI', 'T4 / L4'],
    titleZh: 'AI 设计、海报与 SVG 批量生图',
    titleEn: 'AI Design, Poster & SVG Generation',
    descZh: '支持 Qwen-Image-2.1、Z-Image-Turbo、FLUX Klein、HiDream、Ming-Image 与 Unlimited-SVG，Turbo 自动 8 步加速。',
    descEn: 'Batch generate posters, UI visuals, RGBA layers & SVGs with auto 8-step Turbo.',
  },
  {
    template: 'tts-batch',
    category: 'audio',
    taskType: 'audio',
    requiresInput: true,
    expectedInputName: 'texts.jsonl',
    acceptedExtensions: ['.jsonl'],
    formatHintZh: 'UTF-8 JSONL，每行含 id 与 text 字段，如 {"id":"clip-1","text":"欢迎使用 GPU.Boats"}',
    formatHintEn: 'UTF-8 JSONL with id and text fields for batch neural WAV synthesis',
    defaultModel: 'Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice',
    defaultQuant: 'fp16',
    icon: Waveform,
    tags: ['Qwen3-TTS / Kokoro-82M', 'WAV', 'T4 / CPU'],
    titleZh: '神经网络批量语音合成 (TTS)',
    titleEn: 'Batch Neural Voice Synthesis (TTS)',
    descZh: '使用 Qwen3-TTS（3 秒克隆 / 多语种）或 Kokoro-82M 批量合成自然配音 WAV 音频。',
    descEn: 'Synthesize batch WAV narrations via Qwen3-TTS or ultra-light Kokoro-82M.',
  },
  {
    template: 'music-gen-batch',
    category: 'media',
    taskType: 'audio',
    requiresInput: true,
    expectedInputName: 'prompts.jsonl',
    acceptedExtensions: ['.jsonl'],
    formatHintZh: 'UTF-8 JSONL，每行含 prompt 字段（可选 duration 秒数），产出 WAV 音频',
    formatHintEn: 'UTF-8 JSONL with prompt & optional duration (s) outputting WAV tracks',
    defaultModel: 'ACE-Music/Ace-Step1.5',
    defaultQuant: 'fp16',
    icon: MusicNote,
    tags: ['ACE-Step 1.5 / MiniMax-Music3', 'WAV', 'T4 / A100'],
    titleZh: 'AI 音乐与人声批量作曲',
    titleEn: 'Batch AI Music Generation',
    descZh: '使用 ACE-Step 1.5（MIT 商用）或 MiniMax-Music3（A100/G4 突发）批量生成配乐与完整歌曲。',
    descEn: 'Generate batch music tracks via ACE-Step 1.5 (MIT) or MiniMax-Music3 (A100/G4).',
  },
  {
    template: 'video-gen-batch',
    category: 'media',
    taskType: 'ocr',
    requiresInput: true,
    expectedInputName: 'prompts.jsonl',
    acceptedExtensions: ['.jsonl'],
    formatHintZh: 'UTF-8 JSONL，每行含 prompt 字段，如 {"id":"clip-1","prompt":"Cinematic drone shot..."}',
    formatHintEn: 'UTF-8 JSONL with prompt field outputting MP4 video clips',
    defaultModel: 'Wan-AI/Wan2.2-TI2V-5B',
    defaultQuant: 'bf16',
    icon: FilmStrip,
    tags: ['Wan2.2-TI2V-5B', 'Apache 2.0', 'L4 / A100'],
    titleZh: 'AI 视频批量生成 (Wan2.2)',
    titleEn: 'Batch AI Video Generation (Wan2.2)',
    descZh: '基于通义万相 Wan2.2-TI2V-5B 在 L4/A100 上突发批量生成 MP4 视频素材，完成后自动释放 GPU。',
    descEn: 'Burst batch MP4 generation with Apache 2.0 Wan2.2-TI2V-5B on L4 / A100.',
  },
  {
    template: 'rerank-batch',
    category: 'rag',
    taskType: 'rerank',
    requiresInput: true,
    expectedInputName: 'input.jsonl',
    acceptedExtensions: ['.jsonl'],
    formatHintZh: 'UTF-8 JSONL，每行含 query 与 documents 字段用于批量重排',
    formatHintEn: 'UTF-8 JSONL with query and documents fields for batch reranking',
    defaultModel: 'jinaai/jina-reranker-v3.5',
    defaultQuant: 'fp16',
    icon: Scales,
    tags: ['Jina v3.5', '0.6B', 'T4'],
    titleZh: '搜索结果批量精排 (Rerank)',
    titleEn: 'Search Batch Reranking',
    descZh: '使用 0.6B Jina Reranker v3.5 在 T4 上高速重排检索候选（注意 CC BY-NC 4.0 许可）。',
    descEn: 'Fast 0.6B cross-encoder reranking on T4 (CC BY-NC 4.0 license note).',
  },
  {
    template: 'whisper-transcription',
    category: 'audio',
    taskType: 'audio',
    requiresInput: true,
    expectedInputName: 'input.mp3',
    acceptedExtensions: ['.mp3', '.wav', '.m4a', '.ogg', '.flac'],
    formatHintZh: '支持 .mp3 / .wav / .m4a / .ogg / .flac（单文件 ≤ 50 MB）',
    formatHintEn: 'Supports .mp3 / .wav / .m4a / .ogg / .flac (max 50 MB)',
    defaultModel: 'Systran/faster-whisper-large-v3',
    defaultQuant: 'fp16',
    icon: Waveform,
    tags: ['faster-whisper', 'SRT / JSONL', 'T4'],
    titleZh: '音视频高精度转字幕',
    titleEn: 'Audio to Subtitles',
    descZh: '高速 GPU 语音识别，直接产出带精确时间戳的 JSONL 与标准 SRT 字幕文件。',
    descEn: 'Accelerated GPU speech-to-text outputting timestamped JSONL and SRT subtitles.',
  },
  {
    template: 'llm-eval-arena',
    category: 'llm',
    taskType: 'llm',
    requiresInput: true,
    expectedInputName: 'eval_prompts.jsonl',
    acceptedExtensions: ['.jsonl'],
    formatHintZh: 'UTF-8 JSONL，每行含 prompt 字段，自动依次运行模型 A 与模型 B 并输出对比报告',
    formatHintEn: 'UTF-8 JSONL with prompt field; evaluates Model A & Model B side by side',
    defaultModel: 'Qwen/Qwen3.5-9B',
    defaultQuant: 'awq-4bit',
    icon: Scales,
    tags: ['A/B 评测', 'vLLM', 'L4 / A100'],
    tagsEn: ['A/B Eval', 'vLLM', 'L4 / A100'],
    titleZh: '双模型 A/B 盲测对比 (Eval Arena)',
    titleEn: 'Side-by-Side LLM Eval Arena',
    descZh: '在同一批提示词上顺序评测两款开源大模型，自动输出 eval_report.md 对比报告。',
    descEn: 'Run two open LLMs sequentially on your prompt set and export eval_report.md.',
  },
  {
    template: 'gpu-smoke-test',
    category: 'diagnostic',
    taskType: 'embedding',
    requiresInput: false,
    defaultModel: '',
    defaultQuant: 'fp16',
    icon: TerminalWindow,
    tags: ['免输入', '连通性烟测', 'CPU / T4'],
    tagsEn: ['Zero-Input', 'Smoke Test', 'CPU / T4'],
    titleZh: '显卡与算力环境连通烟测',
    titleEn: 'GPU & Runtime Smoke Test',
    descZh: '无需上传任何文件，2 分钟内低成本验证远端 CPU/GPU 分配、CUDA 可用性与产物回传。',
    descEn: 'Zero-input 2-minute check verifying remote CPU/GPU allocation, CUDA, and artifact download.',
  },
];

interface JsonSchemaProperty {
  type?: string;
  description?: string;
  enum?: string[];
  default?: unknown;
  minimum?: number;
  maximum?: number;
  minLength?: number;
  maxLength?: number;
}

interface TemplateInputState {
  artifactId: string;
  filename: string;
  verifiedByUpload: boolean;
  error?: string | null;
}

export interface QuickStartDraft {
  step: 1 | 2 | 3;
  template: string;
  modelId: string;
  modelBId: string;
  whisperSize: string;
  ocrDpi: number;
  quant: string;
  minutes: number;
  accountId: string;
  accelerator: string;
  acceleratorTouched: boolean;
  maxCu: number;
  reuseNotice?: string | null;
}

export const DEFAULT_QUICKSTART_DRAFT: QuickStartDraft = {
  step: 1,
  template: RECIPES[0].template,
  modelId: RECIPES[0].defaultModel,
  modelBId: 'sensenova/SenseNova-Loop-9B',
  whisperSize: 'large-v3-turbo',
  ocrDpi: 150,
  quant: RECIPES[0].defaultQuant,
  minutes: 20,
  accountId: '',
  accelerator: 'T4',
  acceleratorTouched: false,
  maxCu: 2.0,
  reuseNotice: null,
};

interface QuickStartViewProps {
  client: ApiClient;
  locale: Locale;
  connected: boolean;
  hasAdminScope: boolean;
  isLoading: boolean;
  isError: boolean;
  draft: QuickStartDraft;
  draftRestored?: boolean;
  onDraftChange: (patch: Partial<QuickStartDraft>) => void;
  onResetDraft: () => void;
  accounts: AccountRecord[];
  runtimes: RuntimeRecord[];
  providers: ProviderInfo[];
  templates: TemplateInfo[];
  presets: ModelPresetInfo[];
  recentJobs: JobRecord[];
  onNotify: (tone: 'ok' | 'danger', msg: string) => void;
  onRefresh: () => Promise<void>;
  onInspectJob: (jobId: string) => void;
  onDeployAsEndpoint?: (prefill: EndpointPrefill) => void;
}

export const QuickStartView: React.FC<QuickStartViewProps> = ({
  client,
  locale,
  connected,
  hasAdminScope,
  isLoading,
  isError,
  draft,
  draftRestored = false,
  onDraftChange,
  onResetDraft,
  accounts,
  providers,
  templates,
  presets,
  recentJobs,
  onNotify,
  onRefresh,
  onInspectJob,
  onDeployAsEndpoint,
}) => {
  const t = copy[locale];
  const [catalogView, setCatalogView] = useState<'models' | 'recipes'>('models');
  const [modelFilter, setModelFilter] = useState<string>('all');
  const [recipeFilter, setRecipeFilter] = useState<string>('all');
  const [gpuFilter, setGpuFilter] = useState<'all' | 'T4' | 'L4' | 'G4' | 'A100'>('all');
  const [searchQuery, setSearchQuery] = useState<string>('');
  const catalogTopRef = useRef<HTMLDivElement | null>(null);
  const [moeEngine, setMoeEngine] = useState<'strata' | 'magnitude'>('strata');
  const [moePack, setMoePack] = useState<'balanced' | 'compact' | 'ultra'>('balanced');
  const [extraParamsByTemplate, setExtraParamsByTemplate] = useState<
    Record<string, Record<string, unknown>>
  >({});
  const [copiedModelId, setCopiedModelId] = useState(false);
  const [confirmingLaunch, setConfirmingLaunch] = useState(false);
  const step = draft.step;
  const setStep = (s: 1 | 2 | 3) => onDraftChange({ step: s });

  // Merge all 15 curated recipes + auto-discover any custom backend templates
  const allRecipes = useMemo<RecipeCard[]>(() => {
    const known = new Set(RECIPES.map((r) => r.template));
    const extras: RecipeCard[] = [];
    for (const tpl of templates) {
      if (known.has(tpl.name)) continue;
      const schemaProps = (tpl.parameters_schema.properties ?? {}) as Record<
        string,
        JsonSchemaProperty
      >;
      const defaultModelProp = schemaProps.model_name?.default;
      extras.push({
        template: tpl.name,
        category: 'diagnostic',
        taskType: 'llm',
        requiresInput: tpl.expected_inputs.length > 0,
        expectedInputName: tpl.expected_inputs[0]?.filename,
        defaultModel: typeof defaultModelProp === 'string' ? defaultModelProp : '',
        defaultQuant: 'fp16',
        icon: Cube,
        tags: [`v${tpl.version}`, ...tpl.recommended_accelerators.slice(0, 2)],
        titleZh: tpl.name,
        titleEn: tpl.name,
        descZh: tpl.description,
        descEn: tpl.description,
      });
    }
    return [...RECIPES, ...extras];
  }, [templates]);

  const selectedRecipe = useMemo(
    () => allRecipes.find((r) => r.template === draft.template) ?? allRecipes[0],
    [allRecipes, draft.template]
  );
  const modelId = draft.modelId;
  const setModelId = (v: string) => onDraftChange({ modelId: v });
  const modelBId = draft.modelBId;
  const setModelBId = (v: string) => onDraftChange({ modelBId: v });
  const whisperSize = draft.whisperSize;
  const setWhisperSize = (v: string) => onDraftChange({ whisperSize: v });
  const ocrDpi = draft.ocrDpi;
  const setOcrDpi = (v: number) => onDraftChange({ ocrDpi: v });
  const quant = draft.quant;
  const setQuant = (v: string) => onDraftChange({ quant: v });
  const minutes = draft.minutes;
  const setMinutes = (v: number) => onDraftChange({ minutes: v });
  const [showAdvanced, setShowAdvanced] = useState<boolean>(false);

  const [estimate, setEstimate] = useState<EstimateFitResponse | null>(null);
  const [estimateNote, setEstimateNote] = useState<string | null>(null);
  const [estimateStale, setEstimateStale] = useState<boolean>(false);
  const [estimating, setEstimating] = useState(false);
  const reqSeqRef = useRef(0);

  const rotateIdempotencyKey = () => {
    setIdempotencyKey(`qs-${crypto.randomUUID().slice(0, 12)}`);
  };

  const accountId = draft.accountId;
  const setAccountId = (v: string) => {
    onDraftChange({ accountId: v });
    rotateIdempotencyKey();
  };
  const accelerator = draft.accelerator;
  const setAccelerator = (v: string) => {
    onDraftChange({ accelerator: v });
    rotateIdempotencyKey();
  };
  const acceleratorTouched = draft.acceleratorTouched;
  const setAcceleratorTouched = (v: boolean) => onDraftChange({ acceleratorTouched: v });
  const maxCu = draft.maxCu;
  const setMaxCu = (v: number) => {
    onDraftChange({ maxCu: v });
    rotateIdempotencyKey();
  };
  const [inputsByTemplate, setInputsByTemplate] = useState<Record<string, TemplateInputState>>({});
  const [uploadingFile, setUploadingFile] = useState(false);
  const [quickAccId, setQuickAccId] = useState('my-colab');
  const [quickAccLabel, setQuickAccLabel] = useState('My Colab Account');
  const [creatingAcc, setCreatingAcc] = useState(false);
  const [justRegisteredColabId, setJustRegisteredColabId] = useState<string | null>(null);
  const [copiedAuthCmd, setCopiedAuthCmd] = useState(false);
  const [idempotencyKey, setIdempotencyKey] = useState<string>(
    () => `qs-${crypto.randomUUID().slice(0, 12)}`
  );
  const [launching, setLaunching] = useState(false);
  const [launchError, setLaunchError] = useState<string | null>(null);
  const [createdJobId, setCreatedJobId] = useState<string | null>(null);

  const activeAccount = accountId || accounts[0]?.id || '';
  const activeTemplateInfo = useMemo(
    () => templates.find((tpl) => tpl.name === selectedRecipe.template) ?? null,
    [templates, selectedRecipe.template]
  );

  const schemaProps = useMemo(
    () =>
      ((activeTemplateInfo?.parameters_schema.properties ?? {}) as Record<
        string,
        JsonSchemaProperty
      >),
    [activeTemplateInfo]
  );
  const schemaRequired = useMemo(
    () => new Set(activeTemplateInfo?.parameters_schema.required ?? []),
    [activeTemplateInfo]
  );
  const hasModelParam = useMemo(() => {
    const keys = Object.keys(schemaProps);
    if (keys.length === 0) {
      return selectedRecipe.template !== 'gpu-smoke-test' && selectedRecipe.template !== 'ocr-pdf-parsing';
    }
    return (
      keys.includes('model_name') ||
      keys.includes('model_a') ||
      keys.includes('model_size')
    );
  }, [schemaProps, selectedRecipe.template]);

  const extraSchemaFields = useMemo(() => {
    const managedKeys = new Set<string>(['model_name', 'model_a', 'model_b']);
    if (
      selectedRecipe.template === 'llm-batch-inference' ||
      selectedRecipe.template === 'llm-eval-arena' ||
      selectedRecipe.template === 'translation-batch' ||
      selectedRecipe.template === 'omni-realtime-eval'
    ) {
      managedKeys.add('quantization');
    }
    if (selectedRecipe.template === 'omni-realtime-eval') {
      managedKeys.add('dtype');
    }
    if (selectedRecipe.template === 'whisper-transcription') {
      managedKeys.add('model_size');
    }
    if (selectedRecipe.template === 'moe-tiered-inference') {
      managedKeys.add('engine');
      managedKeys.add('pack');
    }
    if (selectedRecipe.template === 'ocr-pdf-parsing') {
      managedKeys.add('dpi');
    }
    return Object.entries(schemaProps)
      .filter(([key]) => !managedKeys.has(key))
      .map(([key, spec]) => ({
        key,
        spec,
        required: schemaRequired.has(key),
      }));
  }, [schemaProps, schemaRequired, selectedRecipe.template]);

  const currentExtraParams = extraParamsByTemplate[selectedRecipe.template] ?? {};
  const effectiveContextLength = useMemo(() => {
    const raw = currentExtraParams.max_model_len ?? schemaProps.max_model_len?.default;
    const parsed =
      typeof raw === 'number'
        ? raw
        : typeof raw === 'string' && raw.trim() !== ''
          ? Number(raw)
          : NaN;
    if (Number.isFinite(parsed) && parsed >= 128) {
      return Math.max(128, Math.min(131_072, Math.trunc(parsed)));
    }
    return 4096;
  }, [currentExtraParams.max_model_len, schemaProps.max_model_len?.default]);

  const setExtraParam = (key: string, value: unknown) => {
    setExtraParamsByTemplate((prev) => ({
      ...prev,
      [selectedRecipe.template]: {
        ...(prev[selectedRecipe.template] ?? {}),
        [key]: value,
      },
    }));
    if (key === 'max_model_len' || key === 'history_turns') {
      invalidateEstimate();
      return;
    }
    rotateIdempotencyKey();
    setLaunchError(null);
  };

  // Align timeout & allowed accelerators with backend RunTemplateRequest & TemplateInfo
  const maxMinutes = useMemo(() => {
    const tplMaxMin = activeTemplateInfo
      ? Math.floor(activeTemplateInfo.max_timeout_seconds / 60)
      : 120;
    return Math.max(2, Math.min(120, tplMaxMin));
  }, [activeTemplateInfo]);

  const activeAccountObj = useMemo(
    () => accounts.find((a) => a.id === activeAccount) ?? null,
    [accounts, activeAccount]
  );

  const activeProviderInfo = useMemo(
    () =>
      activeAccountObj
        ? providers.find((p) => p.name === activeAccountObj.provider) ?? null
        : null,
    [activeAccountObj, providers]
  );

  const allowedAccelerators = useMemo(() => {
    const tplAccs =
      activeTemplateInfo && Object.keys(activeTemplateInfo.estimated_cu_per_hour).length > 0
        ? Object.keys(activeTemplateInfo.estimated_cu_per_hour)
        : ['T4', 'L4', 'A100', 'G4', 'H100', 'CPU'];
    const provAccs = activeProviderInfo?.accelerators;
    if (provAccs && provAccs.length > 0) {
      const intersection = tplAccs.filter((a) => provAccs.includes(a));
      return intersection.length > 0 ? intersection : provAccs;
    }
    return tplAccs;
  }, [activeTemplateInfo, activeProviderInfo]);

  useEffect(() => {
    if (!allowedAccelerators.includes(accelerator)) {
      const preferred =
        activeTemplateInfo?.recommended_accelerators.find((a) =>
          allowedAccelerators.includes(a)
        ) ?? allowedAccelerators[0];
      if (preferred) setAccelerator(preferred);
    }
  }, [allowedAccelerators, accelerator, activeTemplateInfo]);

  useEffect(() => {
    if (minutes > maxMinutes) {
      setMinutes(maxMinutes);
    }
  }, [minutes, maxMinutes]);

  const currentInput: TemplateInputState = inputsByTemplate[selectedRecipe.template] ?? {
    artifactId: '',
    filename: '',
    verifiedByUpload: false,
    error: null,
  };

  const updateCurrentInput = (patch: Partial<TemplateInputState>) => {
    setInputsByTemplate((prev) => ({
      ...prev,
      [selectedRecipe.template]: {
        ...(prev[selectedRecipe.template] ?? {
          artifactId: '',
          filename: '',
          verifiedByUpload: false,
          error: null,
        }),
        ...patch,
      },
    }));
  };

  const invalidateEstimate = () => {
    reqSeqRef.current += 1;
    setEstimating(false);
    setEstimateStale(true);
    setLaunchError(null);
    setIdempotencyKey(`qs-${crypto.randomUUID().slice(0, 12)}`);
  };

  const runEstimate = async () => {
    const seq = ++reqSeqRef.current;
    setEstimating(true);
    setEstimateNote(null);
    setLaunchError(null);
    try {
      let res: EstimateFitResponse;
      if (selectedRecipe.template === 'gpu-smoke-test' || (!hasModelParam && !modelId.trim())) {
        res = await client.estimateModelFit({
          params_b: 0.05,
          quantization: 'fp16',
          task_type: 'ocr',
          context_length: 512,
          estimated_minutes: minutes,
          fetch_hf: false,
        });
        setEstimateNote(
          locale === 'zh'
            ? '轻量化连通性模板：几乎不占用显存，推荐按需使用 CPU (0.10 CU/小时) 或 T4 快速验通。'
            : 'Lightweight diagnostic template: negligible VRAM usage; CPU (0.10 CU/hr) or T4 recommended.'
        );
      } else if (selectedRecipe.template === 'ocr-pdf-parsing') {
        const hasModel = Boolean(modelId.trim());
        res = await client.estimateModelFit(
          hasModel
            ? {
                model_id: modelId.trim(),
                quantization: quant,
                task_type: 'ocr',
                context_length: 4096,
                estimated_minutes: minutes,
                fetch_hf: true,
              }
            : {
                params_b: 0.2,
                quantization: quant,
                task_type: 'ocr',
                context_length: 4096,
                estimated_minutes: minutes,
                fetch_hf: false,
              }
        );
      } else if (
        selectedRecipe.template === 'whisper-transcription' &&
        modelId.toLowerCase().includes('whisper')
      ) {
        const wb = WHISPER_PARAMS_B[whisperSize] ?? 0.8;
        res = await client.estimateModelFit({
          params_b: wb,
          quantization: quant,
          task_type: 'audio',
          context_length: 4096,
          estimated_minutes: minutes,
          fetch_hf: false,
        });
        setEstimateNote(
          locale === 'zh'
            ? `已按 faster-whisper ${whisperSize}（约 ${wb}B 参数）估算显存与耗时。`
            : `Estimated using faster-whisper ${whisperSize} (~${wb}B params).`
        );
      } else if (selectedRecipe.template === 'llm-eval-arena') {
        const [resA, resB] = await Promise.all([
          client.estimateModelFit({
            model_id: modelId.trim() || undefined,
            quantization: quant,
            task_type: 'llm',
            context_length: effectiveContextLength,
            estimated_minutes: minutes,
            fetch_hf: true,
          }),
          client.estimateModelFit({
            model_id: modelBId.trim() || undefined,
            quantization: quant,
            task_type: 'llm',
            context_length: effectiveContextLength,
            estimated_minutes: minutes,
            fetch_hf: true,
          }),
        ]);
        res = resB.total_vram_gb > resA.total_vram_gb ? resB : resA;
        setEstimateNote(
          locale === 'zh'
            ? `双模型顺序评测：模型 A ≈ ${resA.total_vram_gb} GB，模型 B ≈ ${resB.total_vram_gb} GB，按较高显存需求（${res.total_vram_gb} GB）推荐卡型。`
            : `Dual-model sequential eval: Model A ≈ ${resA.total_vram_gb} GB, Model B ≈ ${resB.total_vram_gb} GB; sizing to peak (${res.total_vram_gb} GB).`
        );
      } else {
        res = await client.estimateModelFit({
          model_id: modelId.trim() || undefined,
          quantization: quant,
          task_type: selectedRecipe.taskType,
          context_length: effectiveContextLength,
          estimated_minutes: minutes,
          fetch_hf: true,
        });
      }
      if (seq !== reqSeqRef.current) return;
      setEstimate(res);
      setEstimateStale(false);
      if (
        !acceleratorTouched &&
        selectedRecipe.template !== 'gpu-smoke-test' &&
        res.recommended_accelerator &&
        allowedAccelerators.includes(res.recommended_accelerator)
      ) {
        setAccelerator(res.recommended_accelerator);
      }
    } catch (err) {
      if (seq !== reqSeqRef.current) return;
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      if (seq === reqSeqRef.current) {
        setEstimating(false);
      }
    }
  };

  const blockedAccelerators = useMemo(() => {
    const blocked = new Set<string>();
    if (estimate && !estimateStale) {
      for (const a of estimate.accelerators) {
        if (a.status === 'oom' || a.status === 'incompatible_arch') {
          blocked.add(a.accelerator);
        }
      }
    }
    return blocked;
  }, [estimate, estimateStale]);

  // Exact backend preflight CU gate calculation: rate * (timeout_seconds / 3600)
  const timeoutSeconds = Math.max(120, Math.min(maxMinutes, minutes) * 60);
  const backendRatePerHr = activeTemplateInfo?.estimated_cu_per_hour[accelerator] ?? null;
  const backendEstCu =
    backendRatePerHr !== null ? Number((backendRatePerHr * (timeoutSeconds / 3600)).toFixed(3)) : null;
  const budgetExceeded = backendEstCu !== null && backendEstCu > maxCu;

  const matchedEstimateAcc =
    estimate && !estimateStale
      ? estimate.accelerators.find((a) => a.accelerator === accelerator) ?? null
      : null;

  // Preflight blockers evaluated BEFORE user clicks confirm
  const preflightBlockers = useMemo(() => {
    const items: string[] = [];
    if (!activeAccount) {
      items.push(
        locale === 'zh'
          ? '尚未选择算力平台账号（请在左侧快捷登记或前往「算力平台」页添加）'
          : 'No compute account selected'
      );
    }
    if (selectedRecipe.requiresInput && !currentInput.artifactId.trim()) {
      items.push(
        locale === 'zh'
          ? `缺少输入文件（需要 ${selectedRecipe.expectedInputName}）`
          : `Missing required input file (${selectedRecipe.expectedInputName})`
      );
    }
    if (uploadingFile) {
      items.push(locale === 'zh' ? '输入文件正在上传中，请稍候' : 'Input file upload in progress');
    }
    if (estimating || estimateStale) {
      items.push(
        locale === 'zh'
          ? '正在等待最新显存与 CU 体检结果，请稍候片刻'
          : 'Waiting for up-to-date VRAM & CU preflight check'
      );
    }
    if (blockedAccelerators.has(accelerator)) {
      items.push(
        locale === 'zh'
          ? `所选 ${accelerator} 未通过显存/架构体检，请更换兼容 GPU`
          : `Selected ${accelerator} failed VRAM/architecture check`
      );
    }
    if (budgetExceeded && backendEstCu !== null) {
      items.push(
        locale === 'zh'
          ? `后端提交前门禁估算为 ${backendEstCu} CU，超过当前硬性上限 ${maxCu.toFixed(1)} CU（请调高上限或缩短预计时长）`
          : `Preflight estimate (${backendEstCu} CU) exceeds hard budget cap (${maxCu.toFixed(1)} CU)`
      );
    }
    if (selectedRecipe.template === 'omni-realtime-eval') {
      const lowModel = modelId.trim().toLowerCase();
      const externalRuntimeHints: Record<string, { zh: string; en: string }> = {
        'openbmb/minicpm-o-4_5': {
          zh: 'MiniCPM-o 4.5 需独立 llama.cpp-omni (GGUF) 或自定义代码环境，不支持在 omni-realtime-eval (vLLM 批处理) 中直接运行；当前仍可在此查看显存与 CU 体检。',
          en: 'MiniCPM-o 4.5 requires llama.cpp-omni (GGUF) or custom code and cannot run in batch vLLM omni-realtime-eval; use Step 2 for VRAM/CU sizing only.',
        },
        'openmoss-team/moss-vl-realtime': {
          zh: 'MOSS-VL-Realtime 需独立 SGLang-Omni 服务端与 -SGLANG 转换权重，不支持直接提交到批处理 vLLM 模板。',
          en: 'MOSS-VL-Realtime requires a dedicated SGLang-Omni server with the -SGLANG checkpoint and cannot run in batch vLLM.',
        },
        'inclusionai/realtime-venus': {
          zh: 'Realtime-Venus 需官方全双工 Harness 运行时，不支持直接提交到批处理 vLLM 模板。',
          en: 'Realtime-Venus requires its upstream full-duplex Harness runtime and cannot run in batch vLLM.',
        },
        'gander-omni/gander': {
          zh: 'Gander 需独立 Omni-Interaction-Agent 双模型运行时（Thinker/Talker/ASR），不支持直接提交到批处理 vLLM 模板。',
          en: 'Gander requires the upstream Omni-Interaction-Agent dual-model runtime and cannot run in batch vLLM.',
        },
      };
      if (lowModel in externalRuntimeHints) {
        items.push(
          locale === 'zh'
            ? externalRuntimeHints[lowModel].zh
            : externalRuntimeHints[lowModel].en
        );
      } else if (quant === 'awq-4bit' && !lowModel.includes('awq')) {
        items.push(
          locale === 'zh'
            ? '所选精度 AWQ 4-bit 需要 AWQ 量化权重仓库；当前未量化模型请改选 FP8、BF16 或 FP16。'
            : 'AWQ 4-bit requires an AWQ-quantized checkpoint repo; choose FP8, BF16, or FP16 for unquantized checkpoints.'
        );
      }
    }
    for (const f of extraSchemaFields) {
      if (!f.required) continue;
      const raw = currentExtraParams[f.key] ?? f.spec.default;
      if (raw === undefined || raw === null || String(raw).trim() === '') {
        items.push(
          locale === 'zh'
            ? `高级选项中必填参数 ${f.key} 尚未填写`
            : `Required template parameter "${f.key}" is empty in Advanced Options`
        );
      }
    }
    return items;
  }, [
    activeAccount,
    selectedRecipe,
    currentInput.artifactId,
    uploadingFile,
    estimating,
    estimateStale,
    blockedAccelerators,
    accelerator,
    budgetExceeded,
    backendEstCu,
    maxCu,
    extraSchemaFields,
    currentExtraParams,
    modelId,
    quant,
    locale,
  ]);

  // Auto-run real VRAM & CU preflight whenever entering Step 2 or parameters become stale
  useEffect(() => {
    if (step !== 2 || !connected) return;
    if (estimate !== null && !estimateStale) return;
    const timer = window.setTimeout(() => {
      void runEstimate();
    }, 120);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    step,
    connected,
    estimate,
    estimateStale,
    modelId,
    modelBId,
    quant,
    minutes,
    whisperSize,
    ocrDpi,
    effectiveContextLength,
  ]);

  // Esc in Step 2 smoothly returns to Step 1
  useEffect(() => {
    if (step !== 2) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      e.preventDefault();
      setConfirmingLaunch(false);
      setStep(1);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [step]);

  useEffect(() => {
    setConfirmingLaunch(false);
  }, [step, modelId, accelerator, quant, minutes, maxCu, activeAccount]);

  const handleLaunchBatch = async () => {
    if (preflightBlockers.length > 0) {
      setLaunchError(preflightBlockers[0]);
      setConfirmingLaunch(false);
      return;
    }

    setLaunching(true);
    setLaunchError(null);
    setConfirmingLaunch(false);
    try {
      const snapTemplate = selectedRecipe.template;
      const snapAcc = accelerator;
      const snapQuant = quant;
      const snapMinutes = minutes;
      const snapMaxCu = maxCu;
      const snapAccount = activeAccount;
      const snapArtifactId = currentInput.artifactId.trim();
      const snapModelA = modelId;
      const snapModelB = modelBId;
      const snapWhisper = whisperSize;
      const snapOcrDpi = ocrDpi;

      const llmQuant = snapQuant === 'awq-4bit' ? 'awq' : snapQuant === 'fp8' ? 'fp8' : 'auto';
      const params: Record<string, unknown> = {};
      if (snapTemplate === 'gpu-smoke-test') {
        // zero parameters required
      } else if (snapTemplate === 'omni-realtime-eval') {
        params.model_name = snapModelA;
        params.quantization = llmQuant;
        params.dtype =
          snapQuant === 'bf16' ? 'bfloat16' : snapQuant === 'fp16' ? 'float16' : 'auto';
      } else if (snapTemplate === 'llm-batch-inference' || snapTemplate === 'translation-batch') {
        params.model_name = snapModelA;
        params.quantization = llmQuant;
      } else if (snapTemplate === 'moe-tiered-inference') {
        params.model_name = snapModelA;
        params.engine = moeEngine;
        params.pack = moePack;
      } else if (snapTemplate === 'llm-eval-arena') {
        params.model_a = snapModelA;
        params.model_b = snapModelB;
        params.quantization = llmQuant;
      } else if (snapTemplate === 'whisper-transcription') {
        params.model_size = snapWhisper;
      } else if (snapTemplate === 'ocr-pdf-parsing') {
        params.dpi = snapOcrDpi;
      } else if (Object.keys(schemaProps).length === 0 || Object.hasOwn(schemaProps, 'model_name')) {
        if (snapModelA.trim()) {
          params.model_name = snapModelA.trim();
        }
      }

      // Merge any extra template schema parameters edited by the user (or required defaults)
      for (const field of extraSchemaFields) {
        if (!Object.hasOwn(schemaProps, field.key)) continue;
        const hasEdited = Object.hasOwn(currentExtraParams, field.key);
        const val = hasEdited ? currentExtraParams[field.key] : field.spec.default;
        if (val === undefined || val === null) continue;
        if (field.spec.type === 'boolean') {
          if (hasEdited || field.required) {
            params[field.key] = Boolean(val);
          }
        } else if (field.spec.type === 'integer') {
          if (val === '' || (!hasEdited && !field.required)) continue;
          const n = Math.trunc(Number(val));
          if (!Number.isNaN(n)) params[field.key] = n;
        } else if (field.spec.type === 'number') {
          if (val === '' || (!hasEdited && !field.required)) continue;
          const n = Number(val);
          if (!Number.isNaN(n)) params[field.key] = n;
        } else {
          const s = String(val).trim();
          if (!s && !field.required) continue;
          if (hasEdited || field.required) {
            params[field.key] = s;
          }
        }
      }

      const job = await client.runTemplate(snapTemplate, {
        account_id: snapAccount,
        idempotency_key: idempotencyKey,
        accelerator: snapAcc,
        params,
        timeout_seconds: Math.max(120, Math.min(maxMinutes, snapMinutes) * 60),
        max_cu_budget: snapMaxCu,
        input_artifact_ids: snapArtifactId ? [snapArtifactId] : [],
      });
      setCreatedJobId(job.id);
      setIdempotencyKey(`qs-${crypto.randomUUID().slice(0, 12)}`);
      setStep(3);
      onNotify(
        'ok',
        locale === 'zh'
          ? `任务 ${job.id.slice(0, 8)} 已提交至 ${snapAcc}`
          : `Job ${job.id.slice(0, 8)} queued on ${snapAcc}`
      );
      await onRefresh();
    } catch (err) {
      setLaunchError(err instanceof Error ? err.message : String(err));
    } finally {
      setLaunching(false);
    }
  };

  // Step 3 strictly tracks the job created in THIS session (never falls back to recentJobs[0])
  const trackedJob = createdJobId
    ? recentJobs.find((j) => j.id === createdJobId) ?? null
    : null;

  const steps = useMemo(
    () => [
      {
        id: 1,
        label: locale === 'zh' ? '选模型' : 'Select Model',
        completed: step > 1,
      },
      {
        id: 2,
        label: locale === 'zh' ? '检显存与预算' : 'VRAM & Budget',
        completed: step > 2 || Boolean(createdJobId),
      },
      {
        id: 3,
        label: locale === 'zh' ? '启动完成' : 'Launched',
        completed: trackedJob?.status === 'succeeded',
        disabled: !createdJobId,
      },
    ],
    [locale, step, createdJobId, trackedJob?.status]
  );

  const categoryCounts = useMemo(() => {
    const counts: Record<string, number> = { all: FULL_MODEL_CATALOG.length };
    for (const m of FULL_MODEL_CATALOG) {
      counts[m.category] = (counts[m.category] ?? 0) + 1;
    }
    return counts;
  }, []);

  const recipeCategoryCounts = useMemo(() => {
    const counts: Record<string, number> = { all: allRecipes.length };
    for (const r of allRecipes) {
      counts[r.category] = (counts[r.category] ?? 0) + 1;
    }
    return counts;
  }, [allRecipes]);

  const filteredModels = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return FULL_MODEL_CATALOG.filter((m) => {
      if (modelFilter !== 'all' && m.category !== modelFilter) return false;
      if (gpuFilter === 'T4' && !m.t4Fit) return false;
      if (gpuFilter === 'L4' && m.preferredGpu !== 'L4') return false;
      if (gpuFilter === 'G4' && m.preferredGpu !== 'G4') return false;
      if (gpuFilter === 'A100' && m.preferredGpu !== 'A100') return false;
      if (!q) return true;
      return (
        m.shortName.toLowerCase().includes(q) ||
        m.id.toLowerCase().includes(q) ||
        m.vendor.toLowerCase().includes(q) ||
        m.paramsLabel.toLowerCase().includes(q) ||
        m.descZh.toLowerCase().includes(q) ||
        m.descEn.toLowerCase().includes(q) ||
        CATEGORY_LABELS[m.category].zh.toLowerCase().includes(q) ||
        CATEGORY_LABELS[m.category].en.toLowerCase().includes(q) ||
        (m.licenseNote?.toLowerCase().includes(q) ?? false)
      );
    });
  }, [modelFilter, gpuFilter, searchQuery]);

  const filteredRecipes = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return allRecipes.filter((rec) => {
      if (recipeFilter !== 'all' && rec.category !== recipeFilter) return false;
      if (!q) return true;
      return (
        rec.titleZh.toLowerCase().includes(q) ||
        rec.titleEn.toLowerCase().includes(q) ||
        rec.template.toLowerCase().includes(q) ||
        rec.descZh.toLowerCase().includes(q) ||
        rec.descEn.toLowerCase().includes(q) ||
        CATEGORY_LABELS[rec.category].zh.toLowerCase().includes(q) ||
        CATEGORY_LABELS[rec.category].en.toLowerCase().includes(q) ||
        rec.tags.some((tag) => tag.toLowerCase().includes(q)) ||
        (rec.tagsEn?.some((tag) => tag.toLowerCase().includes(q)) ?? false)
      );
    });
  }, [allRecipes, recipeFilter, searchQuery]);

  const modelsPagination = useClientPagination(
    filteredModels,
    5,
    LEDGER_PAGE_SIZES,
    `${modelFilter}|${gpuFilter}|${searchQuery}`
  );

  const recipesPagination = useClientPagination(
    filteredRecipes,
    5,
    LEDGER_PAGE_SIZES,
    `${recipeFilter}|${searchQuery}`
  );

  const activeCatalogModel = useMemo(
    () => FULL_MODEL_CATALOG.find((m) => m.id === modelId) ?? null,
    [modelId]
  );

  const getDefaultMinutesForTemplate = (templateName: string): number => {
    if (templateName === 'gpu-smoke-test') return 3;
    const tplInfo = templates.find((t) => t.name === templateName);
    return tplInfo
      ? Math.max(2, Math.min(120, Math.round(tplInfo.default_timeout_seconds / 60)))
      : 20;
  };

  const selectRecipe = (rec: RecipeCard, advanceToStep2 = false) => {
    const tplInfo = templates.find((t) => t.name === rec.template);
    const preferredAcc = tplInfo?.recommended_accelerators[0] ?? 'T4';
    const nextMinutes = getDefaultMinutesForTemplate(rec.template);
    onDraftChange({
      template: rec.template,
      modelId: rec.defaultModel,
      quant: rec.defaultQuant,
      accelerator: preferredAcc,
      acceleratorTouched: false,
      minutes: nextMinutes,
      ...(advanceToStep2 ? { step: 2 } : {}),
    });
    setEstimate(null);
    setEstimateNote(null);
    setEstimateStale(false);
    invalidateEstimate();
  };

  const selectCatalogModel = (m: CatalogModelCard, advanceToStep2 = false) => {
    const isBurst = m.preferredGpu === 'A100' || m.preferredGpu === 'G4';
    const nextMinutes = getDefaultMinutesForTemplate(m.template);
    onDraftChange({
      template: m.template,
      modelId: m.id,
      quant: m.defaultQuant,
      accelerator: m.preferredGpu,
      acceleratorTouched: false,
      minutes: nextMinutes,
      ...(isBurst && maxCu < 5.0 ? { maxCu: 6.0 } : {}),
      ...(m.template === 'whisper-transcription' ? { whisperSize: 'large-v3' } : {}),
      ...(advanceToStep2 ? { step: 2 } : {}),
    });
    if (m.template === 'moe-tiered-inference') {
      setMoeEngine(m.endpointEngine === 'magnitude' ? 'magnitude' : 'strata');
      setMoePack(m.defaultQuant === 'awq-4bit' ? 'compact' : 'balanced');
    }
    setEstimate(null);
    setEstimateNote(null);
    setEstimateStale(false);
    invalidateEstimate();
  };

  const handleResetAll = () => {
    setCreatedJobId(null);
    setLaunchError(null);
    setConfirmingLaunch(false);
    setInputsByTemplate({});
    setExtraParamsByTemplate({});
    setEstimate(null);
    setEstimateStale(false);
    setEstimateNote(null);
    setIdempotencyKey(`qs-${crypto.randomUUID().slice(0, 12)}`);
    onResetDraft();
  };

  const GPU_META: Record<string, { vram: string; noteZh: string; noteEn: string }> = {
    T4: { vram: '16GB', noteZh: '轻量高性价比', noteEn: 'Lightweight & economical' },
    L4: { vram: '24GB', noteZh: '主力多模态与中大模型', noteEn: 'Balanced multimodal & mid LLMs' },
    G4: { vram: '96GB', noteZh: '96GB 突发旗舰性价比之王', noteEn: '96GB burst flagship value' },
    A100: { vram: '40GB', noteZh: '高带宽 BF16/4-bit 突发', noteEn: 'High-bandwidth BF16/4-bit burst' },
    H100: { vram: '80GB', noteZh: '极速旗舰算力', noteEn: 'Maximum throughput burst' },
    CPU: { vram: 'RAM', noteZh: '纯 CPU 零 GPU 消耗', noteEn: 'CPU-only lightweight run' },
  };

  const step2GpuList = useMemo(() => {
    const recommendsCpu =
      activeTemplateInfo?.recommended_accelerators.includes('CPU') ?? false;
    const core = recommendsCpu ? ['CPU', 'T4', 'L4', 'A100'] : ['T4', 'L4', 'G4', 'A100'];
    const merged = core.filter((g) => allowedAccelerators.includes(g));
    for (const g of allowedAccelerators) {
      if (!merged.includes(g) && (recommendsCpu || g !== 'CPU')) merged.push(g);
    }
    if (merged.length === 0) return allowedAccelerators;
    return merged.slice(0, 4);
  }, [allowedAccelerators, activeTemplateInfo]);

  const activeEstimateBar = useMemo(() => {
    const used = estimate?.total_vram_gb ?? null;
    const isCpu = accelerator === 'CPU';
    const cap =
      matchedEstimateAcc?.vram_gb ??
      (isCpu ? 12 : accelerator === 'T4' ? 16 : accelerator === 'L4' ? 24 : accelerator === 'G4' ? 96 : accelerator === 'A100' ? 40 : 80);
    const pct = used !== null && cap > 0 ? Math.min(100, Math.round((used / cap) * 100)) : 0;
    const blocked = blockedAccelerators.has(accelerator);
    return { used, cap, pct, blocked, isCpu };
  }, [estimate, matchedEstimateAcc, accelerator, blockedAccelerators]);

  const hasActiveFilters =
    catalogView === 'models'
      ? modelFilter !== 'all' || gpuFilter !== 'all' || searchQuery.trim().length > 0
      : recipeFilter !== 'all' || searchQuery.trim().length > 0;

  return (
    <div className="space-y-3 animate-panel">
      {/* Draft / Template Reuse Notice */}
      {(draft.reuseNotice || draftRestored) && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-brand-border bg-brand-soft/70 px-4 py-2.5 text-sm">
          <span className="text-ink">
            {draft.reuseNotice ??
              (locale === 'zh'
                ? '已自动恢复本次会话的未提交草稿（不含文件与凭据）。'
                : 'Restored non-sensitive draft from this session (files and credentials are never persisted).')}
          </span>
          <Button
            variant="ghost"
            size="sm"
            onClick={() => {
              if (draft.reuseNotice) {
                onDraftChange({ reuseNotice: null });
              } else {
                handleResetAll();
              }
            }}
          >
            {draft.reuseNotice
              ? locale === 'zh'
                ? '知道了'
                : 'Dismiss'
              : locale === 'zh'
                ? '清空草稿'
                : 'Clear Draft'}
          </Button>
        </div>
      )}

      {/* Centered Breathing 3-Step Stepper (V04) */}
      <Stepper
        steps={steps}
        current={step}
        onSelect={(id) => {
          if (id === 3 && !createdJobId) return;
          setStep(id as 1 | 2 | 3);
        }}
      />

      {/* STEP 1: Calm Zen Ledger — 6-Row Headerless Breathable List (V03 × V04) */}
      {step === 1 && (
        <Card className="overflow-hidden animate-stage-enter">
          <div ref={catalogTopRef} className="px-5 sm:px-8 pt-5 pb-3 space-y-3">
            {/* Stage Header Row */}
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div className="space-y-1">
                <h2 className="text-[22px] font-semibold tracking-[-0.024em] leading-tight text-ink">
                  {catalogView === 'models'
                    ? locale === 'zh'
                      ? '选择一款开源模型'
                      : 'Choose an Open-Weight Model'
                    : locale === 'zh'
                      ? '按任务场景选择模板'
                      : 'Choose by Workload Recipe'}
                </h2>
                <p className="text-sm text-muted">
                  {locale === 'zh'
                    ? '按需拉起，跑完自动释放回 0 CU'
                    : 'Spins up on demand and auto-releases back to 0 CU when finished'}
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2 w-full sm:w-auto">
                <div className="relative flex-1 sm:flex-none sm:w-64">
                  <MagnifyingGlass className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                  <input
                    type="text"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder={
                      catalogView === 'models'
                        ? locale === 'zh'
                          ? '搜索模型或用途…'
                          : 'Search model or use case…'
                        : locale === 'zh'
                          ? '搜索场景或模板名…'
                          : 'Search recipe or template…'
                    }
                    aria-label={locale === 'zh' ? '搜索目录' : 'Search catalog'}
                    className="h-10 w-full rounded-xl border border-hairline bg-canvas pl-9 pr-9 text-sm text-ink placeholder:text-muted focus:border-brand focus:bg-surface focus:outline-none transition-colors"
                  />
                  {searchQuery && (
                    <button
                      type="button"
                      onClick={() => setSearchQuery('')}
                      aria-label={locale === 'zh' ? '清除搜索' : 'Clear search'}
                      className="absolute right-2.5 top-1/2 -translate-y-1/2 text-muted hover:text-ink cursor-pointer"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  )}
                </div>

                <div className="inline-flex rounded-xl border border-hairline bg-canvas p-0.5 text-sm">
                  <button
                    type="button"
                    onClick={() => setCatalogView('models')}
                    className={`rounded-lg px-2.5 py-1.5 font-medium transition-colors cursor-pointer ${
                      catalogView === 'models'
                        ? 'bg-surface text-ink shadow-xs'
                        : 'text-muted hover:text-ink'
                    }`}
                  >
                    {locale === 'zh'
                      ? `模型 (${FULL_MODEL_CATALOG.length})`
                      : `Models (${FULL_MODEL_CATALOG.length})`}
                  </button>
                  <button
                    type="button"
                    onClick={() => setCatalogView('recipes')}
                    className={`rounded-lg px-2.5 py-1.5 font-medium transition-colors cursor-pointer ${
                      catalogView === 'recipes'
                        ? 'bg-surface text-ink shadow-xs'
                        : 'text-muted hover:text-ink'
                    }`}
                  >
                    {locale === 'zh'
                      ? `场景 (${allRecipes.length})`
                      : `Recipes (${allRecipes.length})`}
                  </button>
                </div>
              </div>
            </div>

            {/* Flat Quiet Category Tag Strip (Models & Recipes) + Compact GPU Filter (Models) */}
            <div
              className="flex flex-wrap items-center justify-between gap-2.5 pt-1"
              data-testid="category-filter-bar"
            >
              <div className="flex flex-wrap items-center gap-1">
                {(catalogView === 'models' ? MODEL_CATEGORY_ORDER : RECIPE_CATEGORY_ORDER).map(
                  (catId) => {
                    const count =
                      catalogView === 'models'
                        ? (categoryCounts[catId] ?? 0)
                        : (recipeCategoryCounts[catId] ?? 0);
                    if (catId !== 'all' && count === 0) return null;
                    const activeCat =
                      catalogView === 'models' ? modelFilter === catId : recipeFilter === catId;
                    const label =
                      locale === 'zh' ? CATEGORY_LABELS[catId].zh : CATEGORY_LABELS[catId].en;
                    return (
                      <button
                        key={catId}
                        type="button"
                        data-cat-pill={catId}
                        onClick={() =>
                          catalogView === 'models'
                            ? setModelFilter(catId)
                            : setRecipeFilter(catId)
                        }
                        className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-[13px] transition-colors cursor-pointer ${
                          activeCat
                            ? 'bg-brand-soft text-brand font-medium'
                            : 'text-muted hover:bg-subtle hover:text-ink'
                        }`}
                      >
                        <span>{label}</span>
                        <span
                          className={`font-mono text-xs tabular ${
                            activeCat ? 'text-brand/80' : 'text-muted/70'
                          }`}
                        >
                          {count}
                        </span>
                      </button>
                    );
                  }
                )}
              </div>

              <div className="flex items-center gap-2 shrink-0">
                {hasActiveFilters && (
                  <button
                    type="button"
                    onClick={() => {
                      setSearchQuery('');
                      setModelFilter('all');
                      setRecipeFilter('all');
                      setGpuFilter('all');
                    }}
                    className="text-sm text-muted hover:text-brand transition-colors cursor-pointer"
                  >
                    {locale === 'zh' ? '重置' : 'Reset'}
                  </button>
                )}

                {catalogView === 'models' && (
                  <div className="inline-flex items-center gap-0.5 rounded-lg border border-hairline bg-canvas p-0.5">
                    {(
                      [
                        { id: 'all', label: locale === 'zh' ? '全卡' : 'All' },
                        { id: 'T4', label: 'T4' },
                        { id: 'L4', label: 'L4' },
                        { id: 'G4', label: 'G4' },
                        { id: 'A100', label: 'A100' },
                      ] as const
                    ).map((g) => (
                      <button
                        key={g.id}
                        type="button"
                        onClick={() => setGpuFilter(g.id)}
                        className={`rounded-md px-2 py-1 font-mono text-xs transition-colors cursor-pointer ${
                          gpuFilter === g.id
                            ? 'bg-surface text-brand font-medium shadow-xs'
                            : 'text-muted hover:text-ink'
                        }`}
                      >
                        {g.label}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* Calm 6-Row Headerless Ledger Body */}
          {catalogView === 'models' ? (
            filteredModels.length === 0 ? (
              <div className="border-t border-hairline px-8 py-14 text-center space-y-3">
                <p className="text-sm text-muted">
                  {locale === 'zh'
                    ? '没有匹配当前筛选条件的模型。'
                    : 'No models match the active filters.'}
                </p>
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => {
                    setSearchQuery('');
                    setModelFilter('all');
                    setGpuFilter('all');
                  }}
                >
                  {locale === 'zh' ? '重置全部筛选' : 'Reset Filters'}
                </Button>
              </div>
            ) : (
              <div
                className="border-t border-hairline divide-y divide-hairline"
                data-testid="model-catalog-grid"
              >
                {modelsPagination.pageItems.map((m, idx) => {
                  const active = modelId === m.id;
                  return (
                    <div
                      key={m.id}
                      role="button"
                      tabIndex={0}
                      data-model-card={m.id}
                      style={{ '--row-idx': idx } as React.CSSProperties}
                      onClick={() => selectCatalogModel(m, false)}
                      onDoubleClick={() => selectCatalogModel(m, true)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          selectCatalogModel(m, e.key === 'Enter');
                        }
                      }}
                      className={`animate-ledger-row group relative flex min-h-[68px] items-center justify-between gap-3 sm:gap-4 px-5 sm:px-8 py-3 transition-colors duration-150 cursor-pointer ${
                        active
                          ? 'bg-brand-soft/80'
                          : 'bg-surface hover:bg-subtle/55'
                      }`}
                    >
                      <span
                        className={`absolute left-0 top-0 bottom-0 w-[3px] bg-brand transition-opacity duration-200 ${
                          active ? 'opacity-100' : 'opacity-0 group-hover:opacity-25'
                        }`}
                      />

                      <div className="flex items-center gap-3.5 min-w-0 flex-1">
                        <div className="shrink-0 transition-transform duration-200 ease-out group-hover:scale-[1.04]">
                          <ModelBrandLogo logoKey={m.logoKey} size="md" active={active} />
                        </div>
                        <div className="min-w-0 flex-1">
                          <div className="flex items-center gap-2 min-w-0">
                            <span className="truncate text-[15px] font-semibold tracking-[-0.012em] text-ink">
                              {m.shortName}
                            </span>
                            <span
                              className={`shrink-0 rounded-md border px-2 py-0.5 text-xs font-medium leading-none transition-colors ${
                                active
                                  ? 'border-brand-border/70 bg-surface/80 text-brand'
                                  : 'border-hairline bg-canvas text-muted'
                              }`}
                            >
                              {locale === 'zh'
                                ? CATEGORY_LABELS[m.category].zh
                                : CATEGORY_LABELS[m.category].en}
                            </span>
                            <span className="sm:hidden shrink-0 font-mono text-xs text-muted tabular">
                              {m.preferredGpu}
                            </span>
                          </div>
                          <p className="mt-1 truncate text-[13.5px] text-muted">
                            {locale === 'zh' ? m.descZh : m.descEn}
                          </p>
                        </div>
                      </div>

                      <div className="flex shrink-0 items-center gap-3 sm:gap-4">
                        <span
                          className={`hidden sm:inline font-mono text-[13px] tabular whitespace-nowrap transition-colors ${
                            active
                              ? 'text-brand font-medium'
                              : 'text-muted/85 group-hover:text-secondary'
                          }`}
                        >
                          {m.preferredGpu} · {formatEst15MinCu(m.preferredGpu)}
                        </span>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            selectCatalogModel(m, true);
                          }}
                          className={`group/next inline-flex shrink-0 items-center gap-1 rounded-lg px-2.5 py-1 text-[13.5px] font-medium text-brand hover:bg-brand-soft transition-all duration-150 cursor-pointer ${
                            active
                              ? 'opacity-100'
                              : 'opacity-0 group-hover:opacity-100 group-focus-visible:opacity-100'
                          }`}
                        >
                          <span>{locale === 'zh' ? '继续' : 'Next'}</span>
                          <ArrowRight className="h-3 w-3 transition-transform duration-150 group-hover/next:translate-x-0.5" />
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )
          ) : filteredRecipes.length === 0 ? (
            <div className="border-t border-hairline px-8 py-14 text-center space-y-3">
              <p className="text-sm text-muted">
                {locale === 'zh'
                  ? '没有匹配当前筛选条件的任务场景。'
                  : 'No workload recipes match the active filters.'}
              </p>
              <Button
                variant="secondary"
                size="sm"
                onClick={() => {
                  setSearchQuery('');
                  setRecipeFilter('all');
                }}
              >
                {locale === 'zh' ? '重置全部筛选' : 'Reset Filters'}
              </Button>
            </div>
          ) : (
            <div
              className="border-t border-hairline divide-y divide-hairline"
              data-testid="recipe-catalog-grid"
            >
              {recipesPagination.pageItems.map((rec, idx) => {
                const Icon = rec.icon;
                const active = rec.template === selectedRecipe.template;
                return (
                  <div
                    key={rec.template}
                    role="button"
                    tabIndex={0}
                    data-recipe-card={rec.template}
                    style={{ '--row-idx': idx } as React.CSSProperties}
                    onClick={() => selectRecipe(rec, false)}
                    onDoubleClick={() => selectRecipe(rec, true)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        selectRecipe(rec, e.key === 'Enter');
                      }
                    }}
                    className={`animate-ledger-row group relative flex min-h-[68px] items-center justify-between gap-3 sm:gap-4 px-5 sm:px-8 py-3 transition-colors duration-150 cursor-pointer ${
                      active ? 'bg-brand-soft/80' : 'bg-surface hover:bg-subtle/55'
                    }`}
                  >
                    <span
                      className={`absolute left-0 top-0 bottom-0 w-[3px] bg-brand transition-opacity duration-200 ${
                        active ? 'opacity-100' : 'opacity-0 group-hover:opacity-25'
                      }`}
                    />
                    <div className="flex items-center gap-3.5 min-w-0 flex-1">
                      <div
                        className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border transition-transform duration-200 ease-out group-hover:scale-[1.04] ${
                          active
                            ? 'border-brand-border bg-brand-soft text-brand'
                            : 'border-hairline bg-subtle text-secondary'
                        }`}
                      >
                        <Icon className="h-4 w-4" weight="duotone" />
                      </div>
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2 min-w-0">
                          <span className="truncate text-[15px] font-semibold tracking-[-0.012em] text-ink">
                            {locale === 'zh' ? rec.titleZh : rec.titleEn}
                          </span>
                          <span
                            className={`shrink-0 rounded-md border px-2 py-0.5 text-xs font-medium leading-none transition-colors ${
                              active
                                ? 'border-brand-border/70 bg-surface/80 text-brand'
                                : 'border-hairline bg-canvas text-muted'
                            }`}
                          >
                            {locale === 'zh'
                              ? CATEGORY_LABELS[rec.category].zh
                              : CATEGORY_LABELS[rec.category].en}
                          </span>
                          {!rec.requiresInput && (
                            <span className="hidden sm:inline-flex shrink-0 rounded-md border border-ok/25 bg-ok-soft px-2 py-0.5 text-xs font-medium leading-none text-ok">
                              {locale === 'zh' ? '免输入' : 'Zero-Input'}
                            </span>
                          )}
                        </div>
                        <p className="mt-1 truncate text-[13.5px] text-muted">
                          {locale === 'zh' ? rec.descZh : rec.descEn}
                        </p>
                      </div>
                    </div>
                    <div className="flex shrink-0 items-center gap-3 sm:gap-4">
                      <span
                        className={`hidden sm:inline font-mono text-[13px] transition-colors ${
                          active
                            ? 'text-brand font-medium'
                            : 'text-muted/85 group-hover:text-secondary'
                        }`}
                      >
                        {rec.template}
                      </span>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          selectRecipe(rec, true);
                        }}
                        className={`group/next inline-flex shrink-0 items-center gap-1 rounded-lg px-2.5 py-1 text-[13.5px] font-medium text-brand hover:bg-brand-soft transition-all duration-150 cursor-pointer ${
                          active
                            ? 'opacity-100'
                            : 'opacity-0 group-hover:opacity-100 group-focus-visible:opacity-100'
                        }`}
                      >
                        <span>{locale === 'zh' ? '继续' : 'Next'}</span>
                        <ArrowRight className="h-3 w-3 transition-transform duration-150 group-hover/next:translate-x-0.5" />
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {/* Stage Footer: Inline Pagination + Single Calm Cobalt CTA */}
          <div className="flex flex-wrap items-center justify-between gap-4 border-t border-hairline px-5 sm:px-8 py-3 bg-surface">
            <div className="min-w-0">
              {catalogView === 'models' ? (
                <Pagination
                  page={modelsPagination.page}
                  pageSize={modelsPagination.pageSize}
                  totalItems={modelsPagination.totalItems}
                  onPageChange={modelsPagination.setPage}
                  onPageSizeChange={modelsPagination.setPageSize}
                  pageSizeOptions={modelsPagination.pageSizeOptions}
                  locale={locale}
                  variant="inline"
                  compact
                  testId="pagination-models"
                  scrollTargetRef={catalogTopRef}
                />
              ) : (
                <Pagination
                  page={recipesPagination.page}
                  pageSize={recipesPagination.pageSize}
                  totalItems={recipesPagination.totalItems}
                  onPageChange={recipesPagination.setPage}
                  onPageSizeChange={recipesPagination.setPageSize}
                  pageSizeOptions={recipesPagination.pageSizeOptions}
                  locale={locale}
                  variant="inline"
                  compact
                  testId="pagination-recipes"
                  scrollTargetRef={catalogTopRef}
                />
              )}
            </div>

            <Button
              variant="primary"
              className="group/cta w-full sm:w-auto px-5 py-2.5 text-sm"
              onClick={() => setStep(2)}
            >
              <span>
                {locale === 'zh' ? '下一步：检查显存与费用' : 'Next: VRAM & Cost'}
              </span>
              <ArrowRight className="h-3.5 w-3.5 transition-transform duration-150 group-hover/cta:translate-x-0.5" />
            </Button>
          </div>
        </Card>
      )}

      {/* STEP 2: Spacious Two-Column VRAM Preflight & Budget Stage (V04) */}
      {step === 2 && (
        <Card className="p-5 sm:p-8 space-y-6 animate-stage-enter">
          {/* Top Navigation Bar inside Stage */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <button
              type="button"
              onClick={() => setStep(1)}
              className="inline-flex items-center gap-1.5 text-sm font-medium text-muted hover:text-ink transition-colors cursor-pointer"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              <span>{locale === 'zh' ? '返回重选模型' : 'Back to Models'}</span>
              <span className="hidden sm:inline rounded border border-hairline bg-canvas px-1.5 py-0.5 font-mono text-xs text-muted">
                Esc
              </span>
            </button>

            {modelId.trim() ? (
              <button
                type="button"
                onClick={() => {
                  void navigator.clipboard?.writeText(modelId);
                  setCopiedModelId(true);
                  window.setTimeout(() => setCopiedModelId(false), 1800);
                }}
                className="inline-flex items-center gap-1.5 rounded-lg border border-hairline bg-canvas px-2.5 py-1 font-mono text-[13px] text-secondary hover:border-border-strong hover:text-ink transition-colors cursor-pointer"
              >
                <span className="truncate max-w-[260px]">{modelId}</span>
                {copiedModelId ? (
                  <Check className="h-3 w-3 text-ok shrink-0" />
                ) : (
                  <Copy className="h-3 w-3 text-muted shrink-0" />
                )}
              </button>
            ) : (
              <span className="inline-flex items-center gap-1.5 rounded-lg border border-hairline bg-canvas px-2.5 py-1 font-mono text-[13px] text-muted">
                {selectedRecipe.template}
                {activeTemplateInfo ? ` · v${activeTemplateInfo.version}` : ''}
              </span>
            )}
          </div>

          {/* Model / Recipe Identity Strip */}
          <div className="flex items-start gap-4 border-b border-hairline pb-5">
            {activeCatalogModel || modelId.trim() ? (
              <ModelBrandLogo
                logoKey={activeCatalogModel?.logoKey ?? resolveLogoKeyForModelId(modelId)}
                size="lg"
                active
              />
            ) : (
              <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl border border-brand-border bg-brand-soft text-brand">
                <selectedRecipe.icon className="h-5 w-5" weight="duotone" />
              </div>
            )}
            <div className="min-w-0 flex-1 space-y-1">
              <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-1">
                <h2 className="text-xl font-semibold tracking-[-0.02em] text-ink">
                  {activeCatalogModel?.shortName ??
                    (locale === 'zh' ? selectedRecipe.titleZh : selectedRecipe.titleEn)}
                </h2>
                <span className="font-mono text-sm text-muted">
                  {activeCatalogModel
                    ? `${activeCatalogModel.vendor} · ${activeCatalogModel.paramsLabel}`
                    : selectedRecipe.template}
                </span>
                {activeCatalogModel?.licenseNote && (
                  <Badge tone={activeCatalogModel.licenseWarn ? 'warn' : 'neutral'} mono={false}>
                    {activeCatalogModel.licenseNote}
                  </Badge>
                )}
              </div>
              <p className="text-sm text-muted leading-relaxed">
                {activeCatalogModel
                  ? locale === 'zh'
                    ? activeCatalogModel.descZh
                    : activeCatalogModel.descEn
                  : locale === 'zh'
                    ? selectedRecipe.descZh
                    : selectedRecipe.descEn}
              </p>
            </div>
          </div>

          {/* Generous Two-Column Grid */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
            {/* Left Column: Live VRAM Safety Bar + 2x2 GPU Selector + Optional Input Upload */}
            <div className="lg:col-span-7 space-y-5">
              {/* VRAM Safety Bar */}
              <div className="space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="text-sm font-medium text-secondary">
                      {locale === 'zh' ? '显存安全体检' : 'VRAM Safety Check'}
                    </span>
                    <button
                      type="button"
                      disabled={estimating}
                      onClick={() => void runEstimate()}
                      title={locale === 'zh' ? '重新体检' : 'Re-run check'}
                      className="rounded p-1 text-muted hover:bg-subtle hover:text-ink transition-colors cursor-pointer disabled:opacity-40"
                    >
                      <ArrowsClockwise
                        className={`h-3.5 w-3.5 ${estimating ? 'animate-spin' : ''}`}
                      />
                    </button>
                  </div>

                  {estimating ? (
                    <span className="text-sm text-muted">
                      {locale === 'zh' ? '正在测算…' : 'Checking…'}
                    </span>
                  ) : activeEstimateBar.blocked ? (
                    <Badge tone="danger" mono={false}>
                      {locale === 'zh' ? '显存不足 · 建议升级显卡' : 'OOM · Upgrade GPU'}
                    </Badge>
                  ) : estimate ? (
                    <Badge tone="ok" mono={false}>
                      {locale === 'zh' ? '显存充裕 · 安全运行' : 'VRAM Safe · Ready'}
                    </Badge>
                  ) : null}
                </div>

                {/* Calibrated VRAM Safety Optical Gauge with 80% safe headroom tick */}
                <div className="relative h-2.5 w-full overflow-hidden rounded-full bg-subtle">
                  <div
                    className={`h-full rounded-full transition-all duration-500 ease-[cubic-bezier(0.22,1,0.36,1)] ${
                      activeEstimateBar.blocked ? 'bg-danger' : 'bg-ok'
                    }`}
                    style={{
                      width: `${Math.max(activeEstimateBar.used !== null ? 6 : 0, activeEstimateBar.pct)}%`,
                    }}
                  />
                  <span
                    aria-hidden="true"
                    title={locale === 'zh' ? '80% 安全显存警戒线' : '80% safe headroom marker'}
                    className="pointer-events-none absolute top-0 bottom-0 left-[80%] w-px bg-ink/20"
                  />
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 text-sm text-muted">
                  <span className="font-mono tabular">
                    {activeEstimateBar.used !== null
                      ? activeEstimateBar.isCpu
                        ? locale === 'zh'
                          ? `纯 CPU 模式 · 预计内存占用 ${activeEstimateBar.used} GB`
                          : `CPU Mode · Est. ${activeEstimateBar.used} GB RAM`
                        : locale === 'zh'
                          ? `预计占用 ${activeEstimateBar.used} GB / NVIDIA ${accelerator} ${activeEstimateBar.cap} GB (${activeEstimateBar.pct}%)`
                          : `Est. ${activeEstimateBar.used} GB / NVIDIA ${accelerator} ${activeEstimateBar.cap} GB (${activeEstimateBar.pct}%)`
                      : locale === 'zh'
                        ? `目标加速器：${accelerator}（正在读取实时显存预估…）`
                        : `Target: ${accelerator} (loading live VRAM estimate…)`}
                  </span>
                  {activeEstimateBar.blocked && estimate?.recommended_accelerator && (
                    <button
                      type="button"
                      onClick={() => {
                        setAccelerator(estimate.recommended_accelerator!);
                        setAcceleratorTouched(true);
                      }}
                      className="text-sm font-medium text-brand hover:underline cursor-pointer"
                    >
                      {locale === 'zh'
                        ? `一键切换至 ${estimate.recommended_accelerator}`
                        : `Switch to ${estimate.recommended_accelerator}`}
                    </button>
                  )}
                </div>

                {estimateNote && (
                  <p className="text-[13px] text-muted leading-relaxed">{estimateNote}</p>
                )}

                {estimate?.suggestion && activeEstimateBar.blocked && (
                  <div className="flex items-start gap-2 rounded-xl border border-danger/25 bg-danger-soft px-3.5 py-2.5 text-sm text-danger">
                    <WarningCircle className="mt-0.5 h-4 w-4 shrink-0" weight="fill" />
                    <span>{estimate.suggestion}</span>
                  </div>
                )}
              </div>

              {/* 2x2 Spacious GPU Selector Cards */}
              <div className="space-y-2.5">
                <div className="flex items-center justify-between text-sm">
                  <span className="font-medium text-secondary">
                    {locale === 'zh' ? '运行显卡' : 'GPU Accelerator'}
                  </span>
                  <span className="text-[13px] text-muted">
                    {locale === 'zh' ? '按秒计费 · 随时切换' : 'Billed by usage · Switch anytime'}
                  </span>
                </div>

                <div
                  className={`grid grid-cols-1 gap-3 ${
                    step2GpuList.length === 3
                      ? 'sm:grid-cols-3'
                      : step2GpuList.length === 1
                        ? ''
                        : 'sm:grid-cols-2'
                  }`}
                >
                  {step2GpuList.map((gpu) => {
                    const meta = GPU_META[gpu] ?? {
                      vram: '',
                      noteZh: '按需算力档位',
                      noteEn: 'On-demand tier',
                    };
                    const estAcc =
                      estimate && !estimateStale
                        ? estimate.accelerators.find((a) => a.accelerator === gpu) ?? null
                        : null;
                    const isSelected = accelerator === gpu;
                    const isRec =
                      selectedRecipe.template === 'gpu-smoke-test'
                        ? gpu === (activeTemplateInfo?.recommended_accelerators[0] ?? 'CPU')
                        : estAcc?.status === 'recommended' ||
                          (!estAcc &&
                            (activeCatalogModel?.preferredGpu === gpu ||
                              activeTemplateInfo?.recommended_accelerators[0] === gpu));
                    const isOom =
                      estAcc?.status === 'oom' || estAcc?.status === 'incompatible_arch';

                    return (
                      <button
                        key={gpu}
                        type="button"
                        onClick={() => {
                          setAccelerator(gpu);
                          setAcceleratorTouched(true);
                        }}
                        className={`rounded-xl border p-3.5 text-left transition-all duration-150 ease-out active:scale-[0.985] cursor-pointer ${
                          isSelected
                            ? isOom
                              ? 'border-danger bg-danger-soft/40'
                              : 'border-brand bg-brand-soft/75'
                            : isOom
                              ? 'border-hairline bg-canvas/60 opacity-65 hover:opacity-90'
                              : 'border-hairline bg-canvas/40 hover:border-border-strong hover:bg-surface'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-mono text-sm font-semibold text-ink">
                            {gpu} {estAcc ? `${estAcc.vram_gb}GB` : meta.vram}
                          </span>
                          {isOom ? (
                            <span className="text-[13px] font-medium text-danger shrink-0">
                              {estAcc?.status === 'incompatible_arch'
                                ? locale === 'zh'
                                  ? '不兼容'
                                  : 'Incompat.'
                                : locale === 'zh'
                                  ? '显存不足'
                                  : 'OOM'}
                            </span>
                          ) : isRec ? (
                            <span className="text-[13px] font-medium text-brand shrink-0">
                              {locale === 'zh' ? '推荐' : 'Rec'}
                            </span>
                          ) : null}
                        </div>
                        <div className="mt-1.5 font-mono text-sm text-secondary tabular">
                          {formatEst15MinCu(gpu)}
                        </div>
                        <div className="mt-0.5 text-[13px] text-muted tabular">
                          {estAcc && !isOom
                            ? locale === 'zh'
                              ? `本次约 ${estAcc.estimated_job_cu} CU`
                              : `Est. ${estAcc.estimated_job_cu} CU`
                            : locale === 'zh'
                              ? meta.noteZh
                              : meta.noteEn}
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Required Input Upload (only shown when recipe needs files) */}
              {selectedRecipe.requiresInput && (
                <div className="space-y-2.5 rounded-xl border border-hairline bg-canvas p-4">
                  <div className="flex items-center justify-between gap-2">
                    <span className="flex items-center gap-1.5 text-sm font-medium text-ink">
                      <UploadSimple className="h-3.5 w-3.5 text-brand" />
                      {locale === 'zh' ? '上传输入文件' : 'Upload Input File'}
                    </span>
                    <Badge tone="neutral">{selectedRecipe.expectedInputName}</Badge>
                  </div>
                  {(selectedRecipe.formatHintZh || selectedRecipe.formatHintEn) && (
                    <p className="text-[13px] text-muted leading-relaxed">
                      {locale === 'zh' ? selectedRecipe.formatHintZh : selectedRecipe.formatHintEn}
                    </p>
                  )}
                  <input
                    type="file"
                    accept={selectedRecipe.acceptedExtensions?.join(',')}
                    disabled={uploadingFile}
                    onChange={async (e) => {
                      const f = e.target.files?.[0];
                      if (!f) return;
                      const exts = selectedRecipe.acceptedExtensions ?? [];
                      const lowerName = f.name.toLowerCase();
                      if (exts.length > 0 && !exts.some((ext) => lowerName.endsWith(ext))) {
                        updateCurrentInput({
                          error:
                            locale === 'zh'
                              ? `文件格式不匹配：当前模板仅接受 ${exts.join(' / ')}，已阻止上传 ${f.name}`
                              : `Unsupported extension: expected ${exts.join(' / ')}, got ${f.name}`,
                        });
                        e.target.value = '';
                        return;
                      }
                      setUploadingFile(true);
                      // Clear previous artifactId immediately so a failed replacement upload
                      // can never silently reuse the stale prior input file (Pi P2-4).
                      updateCurrentInput({
                        artifactId: '',
                        filename: '',
                        verifiedByUpload: false,
                        error: null,
                      });
                      try {
                        const art = await client.uploadStagedInput(f);
                        updateCurrentInput({
                          artifactId: art.id,
                          filename: `${art.filename} (${art.sha256.slice(0, 8)})`,
                          verifiedByUpload: true,
                          error: null,
                        });
                        setIdempotencyKey(`qs-${crypto.randomUUID().slice(0, 12)}`);
                        onNotify('ok', `Uploaded ${art.filename}`);
                      } catch (err) {
                        updateCurrentInput({
                          error: err instanceof Error ? err.message : String(err),
                        });
                      } finally {
                        setUploadingFile(false);
                        e.target.value = '';
                      }
                    }}
                    className="block w-full text-sm text-muted file:mr-3 file:rounded-lg file:border file:border-hairline file:bg-surface file:px-3 file:py-1.5 file:text-sm file:font-medium file:text-ink hover:file:bg-subtle file:cursor-pointer"
                  />
                  {uploadingFile && (
                    <p className="text-[13px] font-medium text-brand">
                      {locale === 'zh' ? '正在上传输入文件…' : 'Uploading input file…'}
                    </p>
                  )}
                  {currentInput.error && (
                    <div className="flex items-start gap-1.5 rounded-lg border border-danger/30 bg-danger-soft px-3 py-2 text-[13px] text-danger">
                      <WarningCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" weight="fill" />
                      <span>{currentInput.error}</span>
                    </div>
                  )}
                  {currentInput.verifiedByUpload && currentInput.filename && (
                    <div className="flex items-center justify-between gap-2 font-mono text-[13px] text-ok">
                      <span className="flex items-center gap-1.5 truncate">
                        <CheckCircle className="h-3.5 w-3.5 shrink-0" weight="fill" />
                        <span className="truncate">{currentInput.filename}</span>
                      </span>
                      <button
                        type="button"
                        onClick={() =>
                          updateCurrentInput({
                            artifactId: '',
                            filename: '',
                            verifiedByUpload: false,
                            error: null,
                          })
                        }
                        className="inline-flex items-center gap-1 text-muted hover:text-danger cursor-pointer"
                      >
                        <Trash className="h-3 w-3" />
                        {locale === 'zh' ? '清除' : 'Clear'}
                      </button>
                    </div>
                  )}
                  <input
                    value={currentInput.artifactId}
                    onChange={(e) => {
                      updateCurrentInput({
                        artifactId: e.target.value,
                        filename: '',
                        verifiedByUpload: false,
                        error: null,
                      });
                      setIdempotencyKey(`qs-${crypto.randomUUID().slice(0, 12)}`);
                    }}
                    placeholder={
                      locale === 'zh'
                        ? '或粘贴已上传的 Input Artifact ID'
                        : 'Or paste an existing Input Artifact ID'
                    }
                    className="h-9 w-full rounded-lg border border-hairline bg-surface px-3 font-mono text-sm text-ink focus:border-brand focus:outline-none"
                  />
                </div>
              )}

              {/* Zero-account quick onboarding (respect loading & error states, Pi P2-5) */}
              {isLoading && accounts.length === 0 ? (
                <div className="rounded-xl border border-hairline bg-subtle/60 p-4 space-y-2 animate-pulse">
                  <div className="h-4 w-48 rounded bg-hairline/70" />
                  <div className="h-9 w-full rounded bg-hairline/50" />
                </div>
              ) : isError && accounts.length === 0 ? (
                <div className="rounded-xl border border-danger/30 bg-danger-soft/60 p-4 flex items-center justify-between gap-3">
                  <p className="text-sm text-danger leading-relaxed">
                    {locale === 'zh'
                      ? '算力平台列表加载失败，暂无法确认可用账号，请刷新重试。'
                      : 'Failed to load compute platforms; unable to verify available accounts.'}
                  </p>
                  <Button variant="secondary" size="sm" onClick={() => void onRefresh()}>
                    {locale === 'zh' ? '重试' : 'Retry'}
                  </Button>
                </div>
              ) : (
                accounts.length === 0 && (
                <div className="rounded-xl border border-brand-border bg-brand-soft/60 p-4 space-y-2.5">
                  {!hasAdminScope ? (
                    <p className="text-sm text-secondary leading-relaxed">
                      {locale === 'zh'
                        ? '当前成员账号无权登记算力平台，请联系工作区管理员完成配置。'
                        : 'Member accounts cannot register compute platforms. Please contact a workspace administrator.'}
                    </p>
                  ) : (
                    <>
                      <p className="text-sm font-medium text-ink">
                        {locale === 'zh'
                          ? '尚未登记算力账号，先快捷创建一条记录：'
                          : 'No account registered yet. Create one quickly:'}
                      </p>
                      <div className="flex flex-col sm:flex-row gap-2">
                        <input
                          value={quickAccId}
                          onChange={(e) => setQuickAccId(e.target.value)}
                          placeholder="my-colab"
                          className="h-9 rounded-lg border border-hairline bg-surface px-2.5 font-mono text-sm text-ink"
                        />
                        <input
                          value={quickAccLabel}
                          onChange={(e) => setQuickAccLabel(e.target.value)}
                          placeholder="My Colab Account"
                          className="h-9 flex-1 rounded-lg border border-hairline bg-surface px-2.5 text-sm text-ink"
                        />
                        <Button
                          variant="primary"
                          size="sm"
                          disabled={creatingAcc}
                          onClick={async () => {
                            if (!quickAccId.trim() || !quickAccLabel.trim()) return;
                            setCreatingAcc(true);
                            try {
                              const created = await client.createAccount(
                                quickAccId.trim(),
                                quickAccLabel.trim(),
                                'colab'
                              );
                              setAccountId(created.id);
                              setJustRegisteredColabId(created.id);
                              onNotify('ok', `Account ${created.id} created`);
                              await onRefresh();
                            } catch (err) {
                              onNotify('danger', err instanceof Error ? err.message : String(err));
                            } finally {
                              setCreatingAcc(false);
                            }
                          }}
                        >
                          <Plus className="h-3.5 w-3.5" />
                          {creatingAcc ? '...' : locale === 'zh' ? '快捷登记' : 'Register'}
                        </Button>
                      </div>
                    </>
                  )}
                </div>
                )
              )}

              {justRegisteredColabId && (
                <div className="rounded-xl border border-hairline bg-canvas p-3.5 space-y-2 text-sm">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium text-ink">
                      {locale === 'zh'
                        ? `账号 ${justRegisteredColabId} 已创建 · 真实 Colab 请执行授权命令`
                        : `Account ${justRegisteredColabId} created · Run OAuth CLI for real Colab`}
                    </span>
                    <Badge tone="warn" mono={false}>OAuth</Badge>
                  </div>
                  <div className="flex items-center gap-2">
                    <code className="flex-1 truncate rounded-lg border border-hairline bg-surface px-2.5 py-1.5 font-mono text-[13px] text-ink">
                      gpu-boats accounts auth {justRegisteredColabId}
                    </code>
                    <Button
                      variant="secondary"
                      size="sm"
                      onClick={() => {
                        void navigator.clipboard?.writeText(
                          `gpu-boats accounts auth ${justRegisteredColabId}`
                        );
                        setCopiedAuthCmd(true);
                        window.setTimeout(() => setCopiedAuthCmd(false), 2000);
                      }}
                    >
                      <Copy className="h-3.5 w-3.5" />
                      {copiedAuthCmd ? (locale === 'zh' ? '已复制' : 'Copied') : (locale === 'zh' ? '复制' : 'Copy')}
                    </Button>
                  </div>
                </div>
              )}
            </div>

            {/* Right Column: 15m CU Budget Card + Auto-Release Guard + Collapsible Advanced + Dual Actions */}
            <div className="lg:col-span-5 space-y-3.5 lg:border-l lg:border-hairline lg:pl-8">
              {/* 15m CU Cost Card */}
              <div className="rounded-xl border border-hairline bg-canvas/60 p-4 space-y-2">
                <div className="flex items-center justify-between text-[13px] text-muted">
                  <span>{locale === 'zh' ? '预计费用参考' : 'Estimated Cost'}</span>
                  <span className="truncate font-mono">
                    {activeAccountObj?.label ?? activeAccount ?? '—'}
                  </span>
                </div>
                <div className="flex items-baseline gap-1.5">
                  <span className="font-mono text-[28px] font-semibold tracking-tight text-ink tabular">
                    {locale === 'zh' ? '约 ' : ''}
                    {formatEst15MinCu(accelerator).replace('/15m', '')}
                  </span>
                  <span className="text-sm text-muted">
                    {locale === 'zh' ? '/ 15 分钟' : '/ 15 min'}
                  </span>
                </div>
                <div className="text-[13px] text-muted space-y-0.5 leading-relaxed">
                  <div>
                    {activeAccountObj
                      ? (() => {
                          const unit = resolveBillingUnit(activeAccountObj, providers);
                          const bal = formatAccountBalance(activeAccountObj, providers, locale, 2);
                          if (unit === 'CU') {
                            return activeAccountObj.cu_balance !== null
                              ? locale === 'zh'
                                ? `当前账号余 ${bal}`
                                : `Account balance: ${bal}`
                              : locale === 'zh'
                                ? '实际扣费以 Google Colab 实时计费为准'
                                : 'Actual billing is metered live by Colab';
                          }
                          return locale === 'zh'
                            ? `当前平台（${activeAccountObj.provider}）：${bal} · 实际费用以该平台官网实时计费为准`
                            : `Platform (${activeAccountObj.provider}): ${bal} · metered live by provider`;
                        })()
                      : locale === 'zh'
                        ? '实际扣费以所选算力平台实时计费为准'
                        : 'Actual billing is metered live by your selected provider'}
                    {backendRatePerHr !== null &&
                      (!activeAccountObj ||
                        resolveBillingUnit(activeAccountObj, providers) === 'CU') &&
                      ` · ${backendRatePerHr.toFixed(2)} CU/${locale === 'zh' ? '小时' : 'hr'}`}
                  </div>
                  <div>
                    {locale === 'zh'
                      ? `预算硬上限 ${maxCu.toFixed(1)} CU · 最长 ${minutes} 分钟`
                      : `Hard budget cap ${maxCu.toFixed(1)} CU · Max ${minutes}m`}
                    {backendEstCu !== null && ` (${backendEstCu} CU)`}
                  </div>
                </div>
              </div>

              {/* Emerald Auto-Release Guard Strip */}
              <div className="flex items-center justify-between gap-3 rounded-xl border border-ok/25 bg-ok-soft px-4 py-3">
                <div className="min-w-0">
                  <div className="text-sm font-semibold text-ok">
                    {locale === 'zh' ? '跑完自动释放回 0 CU' : 'Auto-Releases to 0 CU'}
                  </div>
                  <div className="mt-0.5 text-[13px] text-ok/85">
                    {locale === 'zh'
                      ? '任务结束后自动回收显卡，绝不常驻扣费'
                      : 'Auto-stops GPU on exit; never runs 24/7'}
                  </div>
                </div>
                <span className="flex h-5 w-9 shrink-0 items-center justify-end rounded-full bg-ok p-0.5">
                  <span className="h-4 w-4 rounded-full bg-white shadow-xs" />
                </span>
              </div>

              {/* Collapsible Advanced Options (Collapsed by default!) */}
              <div className="rounded-xl border border-hairline bg-surface overflow-hidden">
                <button
                  type="button"
                  onClick={() => setShowAdvanced((v) => !v)}
                  aria-expanded={showAdvanced}
                  className="flex w-full items-center justify-between gap-2 px-4 py-2.5 text-left text-sm hover:bg-subtle/50 transition-colors cursor-pointer"
                >
                  <span className="font-medium text-secondary">
                    {locale === 'zh' ? '高级选项' : 'Advanced Options'}
                  </span>
                  <span className="flex items-center gap-1.5 min-w-0 font-mono text-[13px] text-muted">
                    <span className="truncate">
                      {quant.toUpperCase()} · {minutes}m · {activeAccount || '—'}
                    </span>
                    <CaretDown
                      className={`h-3.5 w-3.5 shrink-0 transition-transform ${
                        showAdvanced ? 'rotate-180' : ''
                      }`}
                    />
                  </span>
                </button>

                {showAdvanced && (
                  <div className="border-t border-hairline bg-canvas/50 p-4 space-y-3 text-sm">
                    <div className="grid grid-cols-2 gap-3">
                      <label className="block space-y-1">
                        <span className="block text-[13px] font-medium text-secondary">
                          {locale === 'zh' ? '量化精度' : 'Quantization'}
                        </span>
                        <div className="relative">
                          <select
                            value={quant}
                            onChange={(e) => {
                              setQuant(e.target.value);
                              invalidateEstimate();
                            }}
                            className="h-9 w-full appearance-none rounded-lg border border-hairline bg-surface pl-2.5 pr-7 font-mono text-sm text-ink focus:border-brand focus:outline-none"
                          >
                            <option value="awq-4bit">AWQ 4-bit</option>
                            <option value="fp8">FP8 (L4/G4+)</option>
                            <option value="fp16">FP16</option>
                            <option value="bf16">BF16 (L4/A100+)</option>
                          </select>
                          <CaretDown className="pointer-events-none absolute right-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                        </div>
                      </label>

                      <label className="block space-y-1">
                        <span className="block text-[13px] font-medium text-secondary">
                          {locale === 'zh'
                            ? `最长时长 (≤${maxMinutes}m)`
                            : `Timeout (≤${maxMinutes}m)`}
                        </span>
                        <input
                          type="number"
                          min={2}
                          max={maxMinutes}
                          value={minutes}
                          onChange={(e) => {
                            const val = Math.max(2, Math.min(maxMinutes, Number(e.target.value) || 20));
                            setMinutes(val);
                            invalidateEstimate();
                          }}
                          className="h-9 w-full rounded-lg border border-hairline bg-surface px-2.5 font-mono text-sm text-ink focus:border-brand focus:outline-none"
                        />
                      </label>
                    </div>

                    <label className="block space-y-1">
                      <span className="block text-[13px] font-medium text-secondary">
                        {locale === 'zh' ? '执行账号' : 'Compute Account'}
                      </span>
                      <div className="relative">
                        <select
                          value={activeAccount}
                          onChange={(e) => setAccountId(e.target.value)}
                          className="h-9 w-full appearance-none rounded-lg border border-hairline bg-surface pl-2.5 pr-7 font-mono text-sm text-ink focus:border-brand focus:outline-none"
                        >
                          {accounts.length === 0 ? (
                            <option value="">{locale === 'zh' ? '暂无账号' : 'No accounts'}</option>
                          ) : (
                            accounts.map((a) => (
                              <option key={a.id} value={a.id}>
                                {a.id} ({a.provider}) — {a.label}
                              </option>
                            ))
                          )}
                        </select>
                        <CaretDown className="pointer-events-none absolute right-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                      </div>
                    </label>

                    <label className="block space-y-1" title={t.terms.cu}>
                      <span className="flex items-center justify-between text-[13px] font-medium text-secondary">
                        <span>{locale === 'zh' ? '预算硬上限' : 'Hard Budget Cap'}</span>
                        <span className="font-mono text-ink tabular">{maxCu.toFixed(1)} CU</span>
                      </span>
                      <input
                        type="range"
                        min={0.5}
                        max={25}
                        step={0.5}
                        value={maxCu}
                        onChange={(e) => setMaxCu(Number(e.target.value))}
                        className="w-full accent-brand cursor-pointer"
                      />
                    </label>

                    {/* Custom HF Model ID & Template-Specific Knobs */}
                    {selectedRecipe.template === 'whisper-transcription' &&
                    modelId.toLowerCase().includes('whisper') ? (
                      <label className="block space-y-1">
                        <span className="block text-[13px] font-medium text-secondary">
                          {locale === 'zh' ? 'Whisper 尺寸' : 'Whisper Size'}
                        </span>
                        <div className="relative">
                          <select
                            value={whisperSize}
                            onChange={(e) => {
                              setWhisperSize(e.target.value);
                              invalidateEstimate();
                            }}
                            className="h-9 w-full appearance-none rounded-lg border border-hairline bg-surface pl-2.5 pr-7 font-mono text-sm text-ink focus:border-brand focus:outline-none cursor-pointer"
                          >
                            <option value="large-v3-turbo">large-v3-turbo (~0.8B)</option>
                            <option value="large-v3">large-v3 (~1.55B)</option>
                            <option value="medium">medium (~0.77B)</option>
                            <option value="small">small (~0.24B)</option>
                            <option value="base">base (~0.07B)</option>
                            <option value="tiny">tiny (~0.04B)</option>
                          </select>
                          <CaretDown className="pointer-events-none absolute right-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                        </div>
                      </label>
                    ) : hasModelParam ? (
                      <label className="block space-y-1">
                        <span className="block text-[13px] font-medium text-secondary">
                          {selectedRecipe.template === 'llm-eval-arena'
                            ? locale === 'zh'
                              ? '对比模型 A (HF ID)'
                              : 'Model A (HF ID)'
                            : locale === 'zh'
                              ? 'Hugging Face 模型 ID'
                              : 'HF Model ID'}
                        </span>
                        <input
                          value={modelId}
                          onChange={(e) => {
                            setModelId(e.target.value);
                            invalidateEstimate();
                          }}
                          list="boats-model-presets"
                          className="h-9 w-full rounded-lg border border-hairline bg-surface px-2.5 font-mono text-sm text-ink focus:border-brand focus:outline-none"
                        />
                        <datalist id="boats-model-presets">
                          {presets.map((p) => (
                            <option key={p.id} value={p.id}>
                              {p.display_name} ({p.params_b}B)
                            </option>
                          ))}
                        </datalist>
                      </label>
                    ) : null}

                    {selectedRecipe.template === 'moe-tiered-inference' && (
                      <div className="grid grid-cols-2 gap-2.5">
                        <label className="block space-y-1">
                          <span className="block text-[13px] font-medium text-secondary">
                            {locale === 'zh' ? '卸载引擎' : 'Engine'}
                          </span>
                          <div className="relative">
                            <select
                              value={moeEngine}
                              onChange={(e) => {
                                setMoeEngine(e.target.value as 'strata' | 'magnitude');
                                rotateIdempotencyKey();
                              }}
                              className="h-9 w-full appearance-none rounded-lg border border-hairline bg-surface pl-2.5 pr-7 font-mono text-sm text-ink focus:border-brand focus:outline-none cursor-pointer"
                            >
                              <option value="strata">Strata</option>
                              <option value="magnitude">Magnitude</option>
                            </select>
                            <CaretDown className="pointer-events-none absolute right-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                          </div>
                        </label>
                        <label className="block space-y-1">
                          <span className="block text-[13px] font-medium text-secondary">
                            {locale === 'zh' ? '显存分级包' : 'VRAM Pack'}
                          </span>
                          <div className="relative">
                            <select
                              value={moePack}
                              onChange={(e) => {
                                const nextPack = e.target.value as 'balanced' | 'compact' | 'ultra';
                                setMoePack(nextPack);
                                onDraftChange({
                                  quant: nextPack === 'compact' ? 'awq-4bit' : 'bf16',
                                  accelerator:
                                    nextPack === 'compact'
                                      ? 'T4'
                                      : nextPack === 'ultra'
                                        ? 'A100'
                                        : 'L4',
                                  acceleratorTouched: false,
                                });
                                invalidateEstimate();
                              }}
                              className="h-9 w-full appearance-none rounded-lg border border-hairline bg-surface pl-2.5 pr-7 font-mono text-sm text-ink focus:border-brand focus:outline-none cursor-pointer"
                            >
                              <option value="balanced">Balanced (L4)</option>
                              <option value="compact">Compact (T4)</option>
                              <option value="ultra">Ultra (A100/G4)</option>
                            </select>
                            <CaretDown className="pointer-events-none absolute right-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                          </div>
                        </label>
                      </div>
                    )}

                    {selectedRecipe.template === 'ocr-pdf-parsing' && (
                      <label className="block space-y-1">
                        <span className="block text-[13px] font-medium text-secondary">PDF DPI</span>
                        <input
                          type="number"
                          min={72}
                          max={300}
                          value={ocrDpi}
                          onChange={(e) => {
                            setOcrDpi(Number(e.target.value) || 150);
                            invalidateEstimate();
                          }}
                          className="h-9 w-full rounded-lg border border-hairline bg-surface px-2.5 font-mono text-sm text-ink focus:border-brand focus:outline-none"
                        />
                      </label>
                    )}

                    {selectedRecipe.template === 'llm-eval-arena' && (
                      <label className="block space-y-1">
                        <span className="block text-[13px] font-medium text-secondary">
                          {locale === 'zh' ? '对比模型 B (HF ID)' : 'Model B (HF ID)'}
                        </span>
                        <input
                          value={modelBId}
                          onChange={(e) => {
                            setModelBId(e.target.value);
                            invalidateEstimate();
                          }}
                          list="boats-model-presets"
                          className="h-9 w-full rounded-lg border border-hairline bg-surface px-2.5 font-mono text-sm text-ink focus:border-brand focus:outline-none"
                        />
                      </label>
                    )}

                    {/* Dynamic Schema Parameters from backend template.yaml */}
                    {extraSchemaFields.length > 0 && (
                      <div
                        className="border-t border-hairline pt-3 space-y-2.5"
                        data-testid="template-schema-params"
                      >
                        <div className="flex items-center justify-between text-[13px] text-muted">
                          <span className="font-medium text-secondary">
                            {locale === 'zh'
                              ? `模板专属参数 (${selectedRecipe.template})`
                              : `Template Parameters (${selectedRecipe.template})`}
                          </span>
                          <span className="font-mono">{extraSchemaFields.length}</span>
                        </div>
                        <div className="grid grid-cols-2 gap-2.5">
                          {extraSchemaFields.map(({ key, spec, required }) => {
                            const val = Object.hasOwn(currentExtraParams, key)
                              ? currentExtraParams[key]
                              : (spec.default ?? '');
                            const isWide =
                              key === 'system_prompt' ||
                              key === 'model_revision' ||
                              spec.type === 'boolean';

                            if (spec.type === 'boolean') {
                              return (
                                <label
                                  key={key}
                                  className="col-span-2 flex cursor-pointer items-center justify-between rounded-lg border border-hairline bg-surface px-2.5 py-1.5 text-sm"
                                >
                                  <span className="font-mono text-[13px] text-secondary">
                                    {key}
                                  </span>
                                  <input
                                    type="checkbox"
                                    checked={Boolean(val)}
                                    onChange={(e) => setExtraParam(key, e.target.checked)}
                                    className="h-3.5 w-3.5 accent-brand"
                                  />
                                </label>
                              );
                            }

                            if (Array.isArray(spec.enum) && spec.enum.length > 0) {
                              return (
                                <label
                                  key={key}
                                  className={`block space-y-1 ${isWide ? 'col-span-2' : ''}`}
                                >
                                  <span className="block font-mono text-[13px] text-secondary">
                                    {key}
                                    {required && <span className="ml-0.5 text-danger">*</span>}
                                  </span>
                                  <div className="relative">
                                    <select
                                      value={String(val || spec.enum[0])}
                                      onChange={(e) => setExtraParam(key, e.target.value)}
                                      className="h-9 w-full appearance-none rounded-lg border border-hairline bg-surface pl-2.5 pr-7 font-mono text-sm text-ink focus:border-brand focus:outline-none cursor-pointer"
                                    >
                                      {spec.enum.map((opt) => (
                                        <option key={opt} value={opt}>
                                          {opt}
                                        </option>
                                      ))}
                                    </select>
                                    <CaretDown className="pointer-events-none absolute right-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                                  </div>
                                </label>
                              );
                            }

                            if (spec.type === 'integer' || spec.type === 'number') {
                              return (
                                <label
                                  key={key}
                                  className={`block space-y-1 ${isWide ? 'col-span-2' : ''}`}
                                >
                                  <span className="block font-mono text-[13px] text-secondary">
                                    {key}
                                    {required && <span className="ml-0.5 text-danger">*</span>}
                                  </span>
                                  <input
                                    type="number"
                                    min={spec.minimum}
                                    max={spec.maximum}
                                    step={spec.type === 'number' ? 'any' : 1}
                                    value={val === undefined || val === null ? '' : String(val)}
                                    placeholder={
                                      spec.default !== undefined ? String(spec.default) : ''
                                    }
                                    onChange={(e) => setExtraParam(key, e.target.value)}
                                    className="h-9 w-full rounded-lg border border-hairline bg-surface px-2.5 font-mono text-sm text-ink focus:border-brand focus:outline-none"
                                  />
                                </label>
                              );
                            }

                            return (
                              <label
                                key={key}
                                className={`block space-y-1 ${isWide ? 'col-span-2' : ''}`}
                              >
                                <span className="block font-mono text-[13px] text-secondary">
                                  {key}
                                  {required && <span className="ml-0.5 text-danger">*</span>}
                                </span>
                                <input
                                  type="text"
                                  value={val === undefined || val === null ? '' : String(val)}
                                  placeholder={
                                    spec.default !== undefined && String(spec.default) !== ''
                                      ? String(spec.default)
                                      : locale === 'zh'
                                        ? '可选'
                                        : 'optional'
                                  }
                                  onChange={(e) => setExtraParam(key, e.target.value)}
                                  className="h-9 w-full rounded-lg border border-hairline bg-surface px-2.5 font-mono text-sm text-ink placeholder:text-muted/60 focus:border-brand focus:outline-none"
                                />
                              </label>
                            );
                          })}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>

              {/* Preflight Blockers / Launch Error */}
              {preflightBlockers.length > 0 && (
                <div
                  role="alert"
                  className="rounded-xl border border-warn/30 bg-warn-soft p-3 space-y-1 text-sm"
                >
                  <div className="font-semibold text-warn">
                    {locale === 'zh' ? '启动前需先处理：' : 'Resolve before launching:'}
                  </div>
                  <ul className="list-disc pl-4 space-y-0.5 text-secondary">
                    {preflightBlockers.map((item, idx) => (
                      <li key={idx}>{item}</li>
                    ))}
                  </ul>
                </div>
              )}

              {launchError && (
                <div
                  role="alert"
                  className="flex items-start gap-2 rounded-xl border border-danger/30 bg-danger-soft p-3 text-sm text-danger"
                >
                  <WarningCircle className="mt-0.5 h-4 w-4 shrink-0" weight="fill" />
                  <div className="min-w-0 break-words">{launchError}</div>
                </div>
              )}

              {/* Primary Dual Actions */}
              <div className="space-y-2.5 pt-1">
                {!confirmingLaunch ? (
                  <Button
                    variant="primary"
                    disabled={launching || preflightBlockers.length > 0}
                    onClick={() => setConfirmingLaunch(true)}
                    className="w-full py-2.5 text-sm"
                  >
                    {launching
                      ? locale === 'zh'
                        ? '正在提交任务…'
                        : 'Submitting…'
                      : locale === 'zh'
                        ? '发起批处理任务'
                        : 'Launch Batch Job'}
                  </Button>
                ) : (
                  <div className="rounded-xl border border-brand-border bg-brand-soft p-3 space-y-2.5 text-sm animate-panel">
                    <p className="text-ink leading-relaxed">
                      {locale === 'zh'
                        ? `确认在 ${accelerator} 上运行 ${activeCatalogModel?.shortName ?? selectedRecipe.template}？（预算上限 ${maxCu.toFixed(1)} CU，完成后自动释放）`
                        : `Launch ${activeCatalogModel?.shortName ?? selectedRecipe.template} on ${accelerator}? (Cap ${maxCu.toFixed(1)} CU, auto-releases on exit)`}
                    </p>
                    <div className="flex items-center gap-2">
                      <Button
                        variant="primary"
                        disabled={launching}
                        onClick={() => void handleLaunchBatch()}
                        className="flex-1"
                      >
                        {launching
                          ? locale === 'zh'
                            ? '启动中…'
                            : 'Launching…'
                          : locale === 'zh'
                            ? '确认并启动'
                            : 'Confirm Launch'}
                      </Button>
                      <Button
                        variant="secondary"
                        disabled={launching}
                        onClick={() => setConfirmingLaunch(false)}
                      >
                        {locale === 'zh' ? '取消' : 'Cancel'}
                      </Button>
                    </div>
                  </div>
                )}

                {onDeployAsEndpoint &&
                  hasModelParam &&
                  Boolean(modelId.trim()) &&
                  selectedRecipe.template !== 'gpu-smoke-test' &&
                  selectedRecipe.template !== 'llm-eval-arena' &&
                  ['embedding', 'rerank', 'llm'].includes(selectedRecipe.taskType) && (
                    <Button
                      variant="secondary"
                      className="w-full py-2.5 text-sm border-ink/20 hover:border-ink/40"
                      onClick={() => {
                        const featured = FULL_MODEL_CATALOG.find((m) => m.id === modelId);
                        const cap =
                          featured?.endpointCap ??
                          (selectedRecipe.taskType === 'embedding'
                            ? 'embedding'
                            : selectedRecipe.taskType === 'rerank'
                              ? 'rerank'
                              : 'llm');
                        const slug =
                          featured?.endpointSlug ??
                          `ep-${modelId.split('/').pop()?.toLowerCase().replace(/[^a-z0-9]+/g, '-').slice(0, 28) ?? 'model'}`;
                        onDeployAsEndpoint({
                          id: slug,
                          name: featured?.shortName ?? modelId.split('/').pop() ?? 'Model Endpoint',
                          capability: cap,
                          engine:
                            featured?.endpointEngine ??
                            (selectedRecipe.template === 'moe-tiered-inference' ? moeEngine : 'auto'),
                          model_name: modelId,
                          quantization:
                            quant === 'awq-4bit'
                              ? 'auto'
                              : accelerator === 'T4' && (quant === 'bf16' || quant === 'fp8')
                                ? 'auto'
                                : quant,
                          accelerator,
                          idle_ttl_seconds: 300,
                          max_daily_cu: accelerator === 'L4' ? 10.0 : 5.0,
                        });
                      }}
                    >
                      <Lightning className="h-3.5 w-3.5 text-brand" weight="duotone" />
                      {locale === 'zh'
                        ? '部署按需 API 端点'
                        : 'Deploy Scale-to-Zero Endpoint'}
                    </Button>
                  )}
              </div>
            </div>
          </div>
        </Card>
      )}

      {/* STEP 3: Serene Concentric Ripple Wake Confirmation & Live Audit (V04) */}
      {step === 3 && (
        <Card className="p-6 sm:p-10 space-y-6 animate-stage-enter">
          {trackedJob ? (
            <div className="mx-auto max-w-2xl text-center space-y-6">
              {/* Calm Harmonic 3-Ring Concentric Wake Instrument */}
              <div className="flex flex-col items-center gap-2" data-motion-slot="wake-ripple">
                <div className="relative flex h-28 w-28 items-center justify-center">
                  <span
                    className={`absolute inset-0 rounded-full border ${
                      trackedJob.status === 'failed'
                        ? 'border-danger/20'
                        : trackedJob.status === 'succeeded'
                          ? 'border-ok/20'
                          : 'border-brand/25 animate-zen-ripple'
                    }`}
                  />
                  <span
                    className={`absolute inset-2.5 rounded-full border ${
                      trackedJob.status === 'failed'
                        ? 'border-danger/30'
                        : trackedJob.status === 'succeeded'
                          ? 'border-ok/30'
                          : 'border-brand/35 animate-zen-ripple-delayed'
                    }`}
                  />
                  <span
                    className={`absolute inset-5 rounded-full border ${
                      trackedJob.status === 'failed'
                        ? 'border-danger/40'
                        : trackedJob.status === 'succeeded'
                          ? 'border-ok/40'
                          : 'border-brand/45 animate-zen-ripple-late'
                    }`}
                  />
                  <span
                    className={`relative flex h-12 w-12 items-center justify-center rounded-full border shadow-xs transition-colors duration-300 ${
                      trackedJob.status === 'failed'
                        ? 'border-danger/40 bg-danger-soft text-danger'
                        : trackedJob.status === 'succeeded'
                          ? 'border-ok/40 bg-ok-soft text-ok'
                          : 'border-brand-border bg-brand-soft text-brand'
                    }`}
                  >
                    {trackedJob.status === 'failed' ? (
                      <WarningCircle className="h-5 w-5" weight="fill" />
                    ) : (
                      <Check className="h-5 w-5" weight="bold" />
                    )}
                  </span>
                </div>
              </div>

              <div className="space-y-1.5">
                <h2 className="text-[22px] font-semibold tracking-[-0.024em] text-ink">
                  {trackedJob.status === 'succeeded'
                    ? locale === 'zh'
                      ? '算力执行完成 · 显卡已释放'
                      : 'Compute Completed · GPU Released'
                    : trackedJob.status === 'failed'
                      ? locale === 'zh'
                        ? '任务执行异常 · 请查看日志'
                        : 'Execution Failed · Inspect Logs'
                      : locale === 'zh'
                        ? '算力已提交 · 任务运行中'
                        : 'Workload Submitted · Running'}
                </h2>
                <p className="text-sm text-muted">
                  {locale === 'zh'
                    ? '每 4 秒自动刷新状态与远端 GPU 释放审计，完成后自动归零，无需守屏等待。'
                    : 'Auto-polling status and GPU cleanup audit every 4 seconds; auto-releases on completion.'}
                </p>
              </div>

              {/* Clean 4-Column Summary Strip */}
              <div className="grid grid-cols-2 sm:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x divide-hairline overflow-hidden rounded-xl border border-hairline bg-canvas/50 text-left">
                <div className="p-3.5 space-y-1">
                  <div className="text-[13px] text-muted">
                    {locale === 'zh' ? '模型 / 任务' : 'Model / Job'}
                  </div>
                  <div className="truncate text-sm font-semibold text-ink">
                    {activeCatalogModel?.shortName ?? trackedJob.template_name ?? 'custom'}
                  </div>
                  <div className="font-mono text-[13px] text-muted">
                    {trackedJob.id.slice(0, 12)}
                  </div>
                </div>

                <div className="p-3.5 space-y-1">
                  <div className="text-[13px] text-muted">
                    {locale === 'zh' ? '显卡与预估' : 'GPU & Est.'}
                  </div>
                  <div className="font-mono text-sm font-semibold text-ink">
                    NVIDIA {String(trackedJob.payload.accelerator ?? accelerator)}
                  </div>
                  <div className="font-mono text-[13px] text-muted tabular">
                    {trackedJob.estimated_cu.toFixed(3)} CU
                  </div>
                </div>

                <div className="p-3.5 space-y-1">
                  <div className="text-[13px] text-muted">
                    {locale === 'zh' ? '执行状态' : 'Status'}
                  </div>
                  <div className="pt-0.5">
                    <Badge tone={statusToTone(trackedJob.status)} mono={false}>
                      {formatJobStatus(trackedJob.status, locale)}
                    </Badge>
                  </div>
                </div>

                <div className="p-3.5 space-y-1">
                  <div className="text-[13px] text-muted">
                    {locale === 'zh' ? '释放审计' : 'Cleanup'}
                  </div>
                  <div className="pt-0.5">
                    <Badge tone={statusToTone(trackedJob.runtime_cleanup_state)} mono={false}>
                      {formatCleanupState(trackedJob.runtime_cleanup_state, locale)}
                    </Badge>
                  </div>
                </div>
              </div>

              {trackedJob.error_message && (
                <div className="rounded-xl border border-danger/30 bg-danger-soft px-4 py-3 text-left text-sm text-danger">
                  <span className="font-mono font-semibold">{trackedJob.error_code}: </span>
                  <span>{trackedJob.error_message}</span>
                </div>
              )}

              {/* Calm Action Buttons */}
              <div className="flex flex-wrap items-center justify-center gap-2.5 pt-1">
                <Button variant="primary" onClick={() => onInspectJob(trackedJob.id)}>
                  <TerminalWindow className="h-3.5 w-3.5" />
                  {locale === 'zh' ? '查看日志与下载产物' : 'Open Logs & Artifacts'}
                </Button>
                <Button
                  variant="secondary"
                  onClick={() => {
                    setCreatedJobId(null);
                    setIdempotencyKey(`qs-${crypto.randomUUID().slice(0, 12)}`);
                    setStep(1);
                  }}
                >
                  {locale === 'zh' ? '返回再选一款模型' : 'Choose Another Model'}
                </Button>
                <Button variant="ghost" onClick={handleResetAll}>
                  {locale === 'zh' ? '清空重来' : 'Start Fresh'}
                </Button>
              </div>
            </div>
          ) : (
            <div className="py-10 text-center space-y-3">
              <p className="text-sm text-muted">
                {locale === 'zh'
                  ? '尚未在本次向导中启动任务，请先在步骤 1–2 完成配置并确认启动。'
                  : 'No job launched in this session yet. Complete steps 1–2 to submit.'}
              </p>
              <Button variant="secondary" size="sm" onClick={() => setStep(1)}>
                {locale === 'zh' ? '返回步骤 1' : 'Back to Step 1'}
              </Button>
            </div>
          )}
        </Card>
      )}
    </div>
  );
};

import {
  ArrowLeft,
  ArrowRight,
  CaretDown,
  ChartBar,
  CheckCircle,
  Copy,
  Cpu,
  Database,
  FileText,
  Gauge,
  Plus,
  Scales,
  TerminalWindow,
  UploadSimple,
  Waveform,
  WarningCircle,
} from '@phosphor-icons/react';
import React, { useMemo, useRef, useState } from 'react';
import {
  type A2UIActionEvent,
  A2UIMessageProcessor,
  type A2UISurfaceState,
} from '../lib/a2ui';
import type {
  AccountRecord,
  ApiClient,
  EstimateFitResponse,
  JobRecord,
  ModelPresetInfo,
  ProviderInfo,
  RuntimeRecord,
} from '../lib/api';
import type { Locale } from '../lib/i18n';
import { A2UISurface } from './A2UISurface';
import {
  Badge,
  Button,
  Card,
  ResourceStrip,
  Stepper,
  statusToTone,
} from './ui/primitives';

interface RecipeCard {
  template: string;
  taskType: 'embedding' | 'rerank' | 'llm' | 'audio' | 'ocr';
  requiresInput: boolean;
  expectedInputName?: string;
  defaultModel: string;
  defaultQuant: 'fp16' | 'awq-4bit' | 'fp8';
  icon: React.ElementType;
  tags: string[];
  titleZh: string;
  titleEn: string;
  descZh: string;
  descEn: string;
}

const RECIPES: RecipeCard[] = [
  {
    template: 'embedding-benchmark',
    taskType: 'embedding',
    requiresInput: false,
    defaultModel: 'BAAI/bge-m3',
    defaultQuant: 'fp16',
    icon: ChartBar,
    tags: ['Zero-Input', 'FP16', 'T4 / L4'],
    titleZh: 'Embedding 吞吐与显存基准',
    titleEn: 'Embedding Benchmark',
    descZh: '无需准备数据文件，一键在远端 GPU 实测多语言向量模型的吞吐量与显存占用。',
    descEn: 'Zero-input benchmark for multilingual embedding throughput and VRAM footprint.',
  },
  {
    template: 'embedding-batch',
    taskType: 'embedding',
    requiresInput: true,
    expectedInputName: 'input.jsonl',
    defaultModel: 'BAAI/bge-m3',
    defaultQuant: 'fp16',
    icon: Database,
    tags: ['JSONL', 'Chunked', 'T4'],
    titleZh: '知识库批量向量化',
    titleEn: 'Knowledge Base Embedding',
    descZh: '将文档或 JSONL 语料批量编码为多语言向量，支持断点分片与高性价比 T4 执行。',
    descEn: 'Encode JSONL corpora into multilingual embeddings with chunked recovery on T4.',
  },
  {
    template: 'llm-batch-inference',
    taskType: 'llm',
    requiresInput: true,
    expectedInputName: 'prompts.jsonl',
    defaultModel: 'Qwen/Qwen3-8B-AWQ',
    defaultQuant: 'awq-4bit',
    icon: Cpu,
    tags: ['vLLM', 'AWQ / FP8', 'L4 / A100'],
    titleZh: '开源大模型离线批处理',
    titleEn: 'Open LLM Batch Inference',
    descZh: '基于 vLLM 离线批量推理 Qwen / Llama 系列摘要、翻译或数据清洗，完成后自动释放 GPU。',
    descEn: 'Offline vLLM batch inference for summarization or extraction with auto GPU release.',
  },
  {
    template: 'llm-eval-arena',
    taskType: 'llm',
    requiresInput: true,
    expectedInputName: 'eval_prompts.jsonl',
    defaultModel: 'Qwen/Qwen3-8B-AWQ',
    defaultQuant: 'awq-4bit',
    icon: Scales,
    tags: ['vLLM', 'A/B Eval', 'Markdown'],
    titleZh: '双模型横向对比评测',
    titleEn: 'Side-by-Side Model Eval',
    descZh: '使用同一批业务提示词并发评测两个开源模型输出质量与延迟，导出 Markdown 报告。',
    descEn: 'Evaluate two open models on identical prompts and export a Markdown report.',
  },
  {
    template: 'whisper-transcription',
    taskType: 'audio',
    requiresInput: true,
    expectedInputName: 'audio.mp3',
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
    template: 'ocr-pdf-parsing',
    taskType: 'ocr',
    requiresInput: true,
    expectedInputName: 'input.pdf',
    defaultModel: 'rapidocr-onnxruntime',
    defaultQuant: 'fp16',
    icon: FileText,
    tags: ['PyMuPDF', 'RapidOCR', 'Markdown'],
    titleZh: '扫描 PDF 解析转 Markdown',
    titleEn: 'PDF OCR to Markdown',
    descZh: '批量渲染扫描版 PDF 页面并提取版面文字，输出结构化 Markdown 文档。',
    descEn: 'Render scanned PDFs and extract structured text into clean Markdown.',
  },
];

interface QuickStartViewProps {
  client: ApiClient;
  locale: Locale;
  connected: boolean;
  hasAdminScope: boolean;
  isLoading: boolean;
  isError: boolean;
  accounts: AccountRecord[];
  runtimes: RuntimeRecord[];
  providers: ProviderInfo[];
  presets: ModelPresetInfo[];
  recentJobs: JobRecord[];
  onNotify: (tone: 'ok' | 'danger', msg: string) => void;
  onRefresh: () => Promise<void>;
  onInspectJob: (jobId: string) => void;
}

export const QuickStartView: React.FC<QuickStartViewProps> = ({
  client,
  locale,
  connected,
  hasAdminScope,
  isLoading,
  isError,
  accounts,
  runtimes,
  providers,
  presets,
  recentJobs,
  onNotify,
  onRefresh,
  onInspectJob,
}) => {
  const [step, setStep] = useState<1 | 2 | 3>(1);
  const [selectedRecipe, setSelectedRecipe] = useState<RecipeCard>(RECIPES[0]);
  const [modelId, setModelId] = useState<string>(RECIPES[0].defaultModel);
  const [modelBId, setModelBId] = useState<string>('Qwen/Qwen2.5-7B-Instruct-AWQ');
  const [whisperSize, setWhisperSize] = useState<string>('large-v3-turbo');
  const [ocrDpi, setOcrDpi] = useState<number>(150);
  const [quant, setQuant] = useState<string>(RECIPES[0].defaultQuant);
  const [minutes, setMinutes] = useState<number>(20);
  const [estimate, setEstimate] = useState<EstimateFitResponse | null>(null);
  const [estimating, setEstimating] = useState(false);
  const reqSeqRef = useRef(0);

  const [accountId, setAccountId] = useState<string>(accounts[0]?.id ?? '');
  const [accelerator, setAccelerator] = useState<string>('T4');
  const [maxCu, setMaxCu] = useState<number>(1.5);
  const [inputArtifactId, setInputArtifactId] = useState<string>('');
  const [uploadedFilename, setUploadedFilename] = useState<string>('');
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
  const [createdJobId, setCreatedJobId] = useState<string | null>(null);

  const activeAccount = accountId || accounts[0]?.id || '';

  const invalidateEstimate = () => {
    reqSeqRef.current += 1;
    setEstimate(null);
    setIdempotencyKey(`qs-${crypto.randomUUID().slice(0, 12)}`);
  };

  const runEstimate = async () => {
    const seq = ++reqSeqRef.current;
    setEstimating(true);
    try {
      const res = await client.estimateModelFit({
        model_id:
          selectedRecipe.template === 'ocr-pdf-parsing'
            ? undefined
            : modelId.trim() || undefined,
        params_b: selectedRecipe.template === 'ocr-pdf-parsing' ? 0.2 : undefined,
        quantization: quant,
        task_type: selectedRecipe.taskType,
        context_length: 4096,
        estimated_minutes: minutes,
        fetch_hf: selectedRecipe.template !== 'ocr-pdf-parsing',
      });
      if (seq !== reqSeqRef.current) return;
      setEstimate(res);
      if (res.recommended_accelerator) {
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
    if (estimate) {
      for (const a of estimate.accelerators) {
        if (a.status === 'oom' || a.status === 'incompatible_arch') {
          blocked.add(a.accelerator);
        }
      }
    }
    return blocked;
  }, [estimate]);

  const effectiveSummaryModel =
    selectedRecipe.template === 'whisper-transcription'
      ? `faster-whisper (${whisperSize})`
      : selectedRecipe.template === 'ocr-pdf-parsing'
        ? `PyMuPDF + RapidOCR (${ocrDpi} DPI)`
        : selectedRecipe.template === 'llm-eval-arena'
          ? `${modelId} vs ${modelBId} (${quant})`
          : selectedRecipe.template === 'llm-batch-inference'
            ? `${modelId} (${quant})`
            : modelId;

  const confirmSurface: A2UISurfaceState = useMemo(() => {
    const proc = new A2UIMessageProcessor();
    proc.processMessage({
      type: 'createSurface',
      surfaceId: 'quickstart_confirm',
      rootId: 'root',
      catalogVersion: 'colab-casa/v1',
      dataModel: {
        recipe: locale === 'zh' ? selectedRecipe.titleZh : selectedRecipe.titleEn,
        model: effectiveSummaryModel,
        gpu: accelerator,
        inputRef:
          inputArtifactId.trim() ||
          (selectedRecipe.requiresInput
            ? locale === 'zh'
              ? '(尚未上传)'
              : '(not uploaded)'
            : locale === 'zh'
              ? '(零输入)'
              : '(zero-input)'),
        budget:
          locale === 'zh'
            ? `预估上限 ≤ ${maxCu} CU（以实扣为准）`
            : `Est. cap <= ${maxCu} CU (best-effort)`,
        account: activeAccount || (locale === 'zh' ? '(未登记账号)' : '(no account)'),
      },
      components: [
        {
          id: 'root',
          type: 'Column',
          props: { gap: 'md' },
          children: ['hdr', 'kv', 'btn'],
        },
        {
          id: 'hdr',
          type: 'Row',
          props: { justify: 'between' },
          children: ['title', 'badge'],
        },
        {
          id: 'title',
          type: 'Heading',
          props: {
            level: 3,
            text:
              locale === 'zh'
                ? '启动前预检确认'
                : 'Preflight Launch Confirmation',
          },
        },
        {
          id: 'badge',
          type: 'Badge',
          props: { label: 'A2UI v1.0', tone: 'brand' },
        },
        {
          id: 'kv',
          type: 'KeyValueTable',
          props: {
            rows: [
              { key: locale === 'zh' ? '任务模板' : 'Template', value: '$.recipe' },
              { key: locale === 'zh' ? '模型 / 参数' : 'Config', value: '$.model' },
              { key: locale === 'zh' ? '目标加速器' : 'Accelerator', value: '$.gpu' },
              { key: locale === 'zh' ? '输入数据' : 'Input', value: '$.inputRef' },
              { key: locale === 'zh' ? '预估预算' : 'Est. Budget', value: '$.budget' },
              { key: locale === 'zh' ? '执行账号' : 'Account', value: '$.account' },
            ],
          },
        },
        {
          id: 'btn',
          type: 'ActionButton',
          props: {
            actionId: 'wizard_launch',
            label: locale === 'zh' ? '确认配置并启动 GPU 任务' : 'Confirm & Launch Job',
            variant: 'primary',
            requiresConfirmation: true,
            confirmLabel:
              locale === 'zh'
                ? `确认在 ${accelerator} 上启动 ${selectedRecipe.template}？（预估 ≤ ${maxCu} CU，完成后自动释放 GPU）`
                : `Launch ${selectedRecipe.template} on ${accelerator}? (Est. <= ${maxCu} CU; auto-releases GPU on exit.)`,
          },
        },
      ],
    });
    return proc.getSurface('quickstart_confirm')!;
  }, [
    locale,
    selectedRecipe,
    effectiveSummaryModel,
    accelerator,
    maxCu,
    activeAccount,
    inputArtifactId,
  ]);

  const handleConfirmAction = async (ev: A2UIActionEvent) => {
    if (ev.actionId !== 'wizard_launch') return;
    if (!activeAccount) {
      onNotify(
        'danger',
        locale === 'zh'
          ? '请先在左侧快捷登记或前往「账号与凭证」页添加算力账号'
          : 'Register a compute account first'
      );
      return;
    }
    if (blockedAccelerators.has(accelerator)) {
      onNotify(
        'danger',
        locale === 'zh'
          ? `当前所选 ${accelerator} 未通过显存/精度体检，请更换推荐 GPU`
          : `Selected ${accelerator} failed VRAM/precision check; pick a compatible GPU`
      );
      return;
    }
    if (selectedRecipe.requiresInput && !inputArtifactId.trim()) {
      onNotify(
        'danger',
        locale === 'zh'
          ? `该模板需要输入文件 (${selectedRecipe.expectedInputName})，请先上传或填入 Artifact ID`
          : `This template requires ${selectedRecipe.expectedInputName}; upload a file or provide an Artifact ID first.`
      );
      return;
    }

    setLaunching(true);
    try {
      const llmQuant = quant === 'awq-4bit' ? 'awq' : quant === 'fp8' ? 'fp8' : 'auto';
      let params: Record<string, unknown>;
      if (selectedRecipe.template === 'llm-batch-inference') {
        params = { model_name: modelId, quantization: llmQuant };
      } else if (selectedRecipe.template === 'llm-eval-arena') {
        params = { model_a: modelId, model_b: modelBId, quantization: llmQuant };
      } else if (selectedRecipe.template === 'whisper-transcription') {
        params = { model_size: whisperSize };
      } else if (selectedRecipe.template === 'ocr-pdf-parsing') {
        params = { dpi: ocrDpi };
      } else {
        params = { model_name: modelId };
      }

      const job = await client.runTemplate(selectedRecipe.template, {
        account_id: activeAccount,
        idempotency_key: idempotencyKey,
        accelerator,
        params,
        timeout_seconds: Math.max(120, minutes * 60),
        max_cu_budget: maxCu,
        input_artifact_ids: inputArtifactId.trim() ? [inputArtifactId.trim()] : [],
      });
      setCreatedJobId(job.id);
      setIdempotencyKey(`qs-${crypto.randomUUID().slice(0, 12)}`);
      setStep(3);
      onNotify('ok', `Job ${job.id.slice(0, 8)} queued on ${accelerator}`);
      await onRefresh();
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setLaunching(false);
    }
  };

  const trackedJob = createdJobId
    ? recentJobs.find((j) => j.id === createdJobId) ?? null
    : recentJobs[0] ?? null;

  const steps = useMemo(
    () => [
      {
        id: 1,
        label: locale === 'zh' ? '选择模板与配置' : 'Template & Config',
        description: locale === 'zh' ? '参数设定与显存/CU 体检' : 'Parameters & VRAM check',
      },
      {
        id: 2,
        label: locale === 'zh' ? '账号、输入与预检' : 'Account & Preflight',
        description: locale === 'zh' ? '数据上传与 A2UI 确认' : 'Input upload & A2UI confirm',
      },
      {
        id: 3,
        label: locale === 'zh' ? '执行进度与产物' : 'Execution & Artifacts',
        description: locale === 'zh' ? '实时日志与自动释放核查' : 'Live logs & release audit',
      },
    ],
    [locale]
  );

  return (
    <div className="space-y-5 animate-panel">
      {/* Core Resource Overview Strip (zero fake metrics) */}
      <ResourceStrip
        locale={locale}
        connected={connected}
        isLoading={isLoading}
        isError={isError}
        accounts={accounts}
        runtimes={runtimes}
        jobs={recentJobs}
        providers={providers}
      />

      {/* Horizontal Stepper */}
      <Stepper
        steps={steps}
        current={step}
        onSelect={(id) => setStep(id as 1 | 2 | 3)}
      />

      {/* STEP 1: Template Cards + Dynamic Config & VRAM/CU Preflight */}
      {step === 1 && (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
          {/* Left: Recipe Cards */}
          <div className="xl:col-span-7 space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-muted">
                {locale === 'zh' ? '计算任务模板' : 'Compute Recipes'}
              </h2>
              <span className="font-mono text-[11px] text-muted">
                {RECIPES.length} {locale === 'zh' ? '个开箱配方' : 'recipes'}
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {RECIPES.map((rec) => {
                const Icon = rec.icon;
                const active = rec.template === selectedRecipe.template;
                return (
                  <button
                    key={rec.template}
                    type="button"
                    onClick={() => {
                      setSelectedRecipe(rec);
                      setModelId(rec.defaultModel);
                      setQuant(rec.defaultQuant);
                      invalidateEstimate();
                    }}
                    className={`group flex flex-col justify-between text-left rounded-lg border p-4 transition-colors cursor-pointer ${
                      active
                        ? 'border-brand bg-brand-soft/45'
                        : 'border-hairline bg-surface hover:border-border-strong hover:bg-subtle/40'
                    }`}
                  >
                    <div>
                      <div className="flex items-start justify-between gap-2.5">
                        <div
                          className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-md border ${
                            active
                              ? 'border-brand-border bg-brand-soft text-brand'
                              : 'border-hairline bg-subtle text-secondary group-hover:text-ink'
                          }`}
                        >
                          <Icon className="h-4 w-4" weight="duotone" />
                        </div>
                        {active && (
                          <Badge tone="brand" mono={false}>
                            {locale === 'zh' ? '已选择' : 'Selected'}
                          </Badge>
                        )}
                      </div>
                      <h3 className="mt-3 text-sm font-semibold text-ink leading-snug">
                        {locale === 'zh' ? rec.titleZh : rec.titleEn}
                      </h3>
                      <p className="mt-1 text-xs text-muted leading-relaxed">
                        {locale === 'zh' ? rec.descZh : rec.descEn}
                      </p>
                    </div>

                    <div className="mt-3.5 flex flex-wrap gap-1.5 pt-2.5 border-t border-hairline/70">
                      {rec.tags.map((tag) => (
                        <span
                          key={tag}
                          className="rounded border border-hairline bg-canvas px-1.5 py-0.5 font-mono text-[10px] text-muted"
                        >
                          {tag}
                        </span>
                      ))}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Right: Dynamic Configuration + VRAM & CU Preflight */}
          <Card className="xl:col-span-5 p-5 space-y-4">
            <div className="flex items-start justify-between gap-3 border-b border-hairline pb-3.5">
              <div>
                <div className="flex items-center gap-2">
                  <Gauge className="h-4 w-4 text-brand" weight="duotone" />
                  <h2 className="text-sm font-semibold text-ink">
                    {locale === 'zh' ? '模板参数与显存体检' : 'Parameters & VRAM Preflight'}
                  </h2>
                </div>
                <p className="mt-1 font-mono text-[11px] text-muted">
                  {selectedRecipe.template}
                </p>
              </div>
              <Badge tone="neutral">T4 · L4 · A100 · G4</Badge>
            </div>

            <div className="space-y-3">
              {selectedRecipe.template === 'whisper-transcription' ? (
                <label className="block space-y-1">
                  <span className="block text-xs font-medium text-secondary">
                    {locale === 'zh' ? 'Whisper 模型尺寸' : 'Whisper Model Size'}
                  </span>
                  <div className="relative">
                    <select
                      value={whisperSize}
                      onChange={(e) => {
                        setWhisperSize(e.target.value);
                        invalidateEstimate();
                      }}
                      className="h-8 w-full appearance-none rounded-md border border-hairline bg-canvas pl-2.5 pr-8 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                    >
                      <option value="large-v3-turbo">large-v3-turbo (Recommended)</option>
                      <option value="large-v3">large-v3</option>
                      <option value="medium">medium</option>
                      <option value="small">small</option>
                    </select>
                    <CaretDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                  </div>
                </label>
              ) : selectedRecipe.template === 'ocr-pdf-parsing' ? (
                <label className="block space-y-1">
                  <span className="block text-xs font-medium text-secondary">
                    {locale === 'zh' ? 'PDF 渲染 DPI' : 'PDF Render DPI'}
                  </span>
                  <input
                    type="number"
                    min={72}
                    max={300}
                    value={ocrDpi}
                    onChange={(e) => {
                      setOcrDpi(Number(e.target.value) || 150);
                      invalidateEstimate();
                    }}
                    className="h-8 w-full rounded-md border border-hairline bg-canvas px-2.5 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                  />
                </label>
              ) : (
                <>
                  <label className="block space-y-1">
                    <span className="block text-xs font-medium text-secondary">
                      {selectedRecipe.template === 'llm-eval-arena'
                        ? locale === 'zh'
                          ? '候选模型 A (HF Model ID)'
                          : 'Model A (HF Model ID)'
                        : locale === 'zh'
                          ? 'Hugging Face 模型 ID 或预置'
                          : 'HF Model ID or Preset'}
                    </span>
                    <input
                      value={modelId}
                      onChange={(e) => {
                        setModelId(e.target.value);
                        invalidateEstimate();
                      }}
                      list="casa-model-presets"
                      className="h-8 w-full rounded-md border border-hairline bg-canvas px-2.5 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                    />
                    <datalist id="casa-model-presets">
                      {presets.map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.display_name} ({p.params_b}B)
                        </option>
                      ))}
                    </datalist>
                  </label>

                  {selectedRecipe.template === 'llm-eval-arena' && (
                    <label className="block space-y-1">
                      <span className="block text-xs font-medium text-secondary">
                        {locale === 'zh' ? '候选模型 B (HF Model ID)' : 'Model B (HF Model ID)'}
                      </span>
                      <input
                        value={modelBId}
                        onChange={(e) => {
                          setModelBId(e.target.value);
                          invalidateEstimate();
                        }}
                        list="casa-model-presets"
                        className="h-8 w-full rounded-md border border-hairline bg-canvas px-2.5 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                      />
                    </label>
                  )}
                </>
              )}

              <div className="grid grid-cols-2 gap-3">
                <label className="block space-y-1">
                  <span className="block text-xs font-medium text-secondary">
                    {locale === 'zh' ? '量化精度' : 'Quantization'}
                  </span>
                  <div className="relative">
                    <select
                      value={quant}
                      onChange={(e) => {
                        setQuant(e.target.value);
                        invalidateEstimate();
                      }}
                      className="h-8 w-full appearance-none rounded-md border border-hairline bg-canvas pl-2.5 pr-8 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                    >
                      <option value="awq-4bit">AWQ 4-bit</option>
                      <option value="fp8">FP8 (L4/G4/H100)</option>
                      <option value="fp16">FP16</option>
                      <option value="bf16">BF16 (L4/A100+)</option>
                    </select>
                    <CaretDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                  </div>
                </label>

                <label className="block space-y-1">
                  <span className="block text-xs font-medium text-secondary">
                    {locale === 'zh' ? '预计时长 (分钟)' : 'Est. Minutes'}
                  </span>
                  <input
                    type="number"
                    min={5}
                    max={240}
                    value={minutes}
                    onChange={(e) => {
                      setMinutes(Number(e.target.value) || 20);
                      invalidateEstimate();
                    }}
                    className="h-8 w-full rounded-md border border-hairline bg-canvas px-2.5 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                  />
                </label>
              </div>

              <div className="flex items-center gap-2 pt-1">
                <Button
                  variant="secondary"
                  disabled={estimating}
                  onClick={() => void runEstimate()}
                  className="flex-1"
                >
                  <Gauge className="h-3.5 w-3.5 text-brand" />
                  {estimating
                    ? locale === 'zh'
                      ? '体检中...'
                      : 'Checking...'
                    : locale === 'zh'
                      ? '运行显存与 CU 体检'
                      : 'Run VRAM & CU Check'}
                </Button>
                <Button variant="primary" onClick={() => setStep(2)}>
                  {locale === 'zh' ? '下一步' : 'Continue'}
                  <ArrowRight className="h-3.5 w-3.5" />
                </Button>
              </div>
            </div>

            {/* Dynamic Preflight Estimate Result */}
            {estimate ? (
              <div className="rounded-md border border-hairline bg-canvas p-3.5 space-y-3 text-xs">
                <div className="flex items-center justify-between gap-2 border-b border-hairline pb-2.5">
                  <div className="font-mono text-muted">
                    {estimate.params_b}B · {estimate.quantization} · {estimate.source}
                  </div>
                  <div className="font-mono font-semibold text-ink tabular">
                    ≈ {estimate.total_vram_gb} GB VRAM
                  </div>
                </div>

                {estimate.suggestion && (
                  <div className="flex items-start gap-2 rounded border border-danger/30 bg-danger-soft px-2.5 py-2 text-[11px] text-danger">
                    <WarningCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" weight="fill" />
                    <span>{estimate.suggestion}</span>
                  </div>
                )}

                <div className="space-y-1.5">
                  {estimate.accelerators.map((a) => {
                    const blocked = a.status === 'oom' || a.status === 'incompatible_arch';
                    const isSelected = accelerator === a.accelerator;
                    return (
                      <button
                        key={a.accelerator}
                        type="button"
                        disabled={blocked}
                        onClick={() => setAccelerator(a.accelerator)}
                        className={`w-full flex items-center justify-between gap-2 rounded-md border px-3 py-2 font-mono text-[11px] transition-colors cursor-pointer disabled:cursor-not-allowed disabled:opacity-45 ${
                          isSelected
                            ? 'border-brand bg-brand-soft/60 text-ink'
                            : 'border-hairline bg-surface text-secondary hover:border-border-strong'
                        }`}
                      >
                        <span className="flex items-center gap-2">
                          <span className="font-semibold text-ink">{a.accelerator}</span>
                          <span className="text-muted">{a.vram_gb} GB</span>
                        </span>
                        <span className="flex items-center gap-2 tabular">
                          {a.status === 'recommended' ? (
                            <>
                              <Badge tone="brand">REC</Badge>
                              <span className="text-ink">~{a.estimated_job_cu} CU</span>
                            </>
                          ) : a.status === 'fits' ? (
                            <span className="text-ok">~{a.estimated_job_cu} CU</span>
                          ) : a.status === 'incompatible_arch' ? (
                            <span className="text-danger">
                              {locale === 'zh' ? '架构不兼容' : 'Incompatible'}
                            </span>
                          ) : (
                            <span className="text-danger">
                              {locale === 'zh' ? '显存不足' : 'OOM'}
                            </span>
                          )}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            ) : (
              <div className="rounded-md border border-dashed border-hairline bg-canvas px-3.5 py-3 text-xs text-muted">
                {locale === 'zh'
                  ? '点击「运行显存与 CU 体检」，将按所选模型权重、量化精度与运行时长动态推荐最省 CU 的 GPU 卡型。'
                  : 'Run VRAM & CU Check to dynamically match model weights and quantization against T4 / L4 / A100 / G4.'}
              </div>
            )}
          </Card>
        </div>
      )}

      {/* STEP 2: Account, Input Upload, Budget & A2UI Confirm */}
      {step === 2 && (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
          <Card className="xl:col-span-6 p-5 space-y-4">
            <div className="flex items-center justify-between border-b border-hairline pb-3">
              <h2 className="text-sm font-semibold text-ink">
                {locale === 'zh' ? '执行账号、输入与预算护栏' : 'Account, Input & Guardrails'}
              </h2>
              <Button variant="ghost" size="sm" onClick={() => setStep(1)}>
                <ArrowLeft className="h-3.5 w-3.5" />
                {locale === 'zh' ? '返回上一步' : 'Back'}
              </Button>
            </div>

            <label className="block space-y-1">
              <span className="block text-xs font-medium text-secondary">
                {locale === 'zh' ? '算力执行账号' : 'Compute Account'}
              </span>
              <div className="relative">
                <select
                  value={activeAccount}
                  onChange={(e) => setAccountId(e.target.value)}
                  className="h-8 w-full appearance-none rounded-md border border-hairline bg-canvas pl-2.5 pr-8 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                >
                  {accounts.length === 0 ? (
                    <option value="">
                      {locale === 'zh' ? '暂无账号（可在下方快捷登记）' : 'No accounts yet'}
                    </option>
                  ) : (
                    accounts.map((a) => (
                      <option key={a.id} value={a.id}>
                        {a.id} ({a.provider}) — {a.label}
                      </option>
                    ))
                  )}
                </select>
                <CaretDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
              </div>
            </label>

            {accounts.length === 0 && (
              <div className="rounded-md border border-brand-border bg-brand-soft/60 p-3.5 space-y-2.5">
                {!hasAdminScope ? (
                  <p className="text-xs text-secondary leading-relaxed">
                    {locale === 'zh'
                      ? '当前连接的 API Key 缺少 admin 作用域，无法直接登记新账号。请点击右上角连接状态，使用控制平面生成的 Admin Key（.bootstrap_api_key）重新连接。'
                      : 'Your current API key lacks the admin scope required to register accounts. Reconnect with the Admin Key (.bootstrap_api_key) from the top bar.'}
                  </p>
                ) : (
                  <>
                    <p className="text-xs font-medium text-ink">
                      {locale === 'zh'
                        ? '尚未登记算力账号？可先创建账号记录（真实 Colab 需随后在终端完成 OAuth 授权）：'
                        : 'No account registered yet. Create an account record first (real Colab requires OAuth via CLI):'}
                    </p>
                    <div className="flex flex-col sm:flex-row gap-2">
                      <input
                        value={quickAccId}
                        onChange={(e) => setQuickAccId(e.target.value)}
                        placeholder="my-colab"
                        className="h-8 rounded-md border border-hairline bg-surface px-2.5 font-mono text-xs text-ink"
                      />
                      <input
                        value={quickAccLabel}
                        onChange={(e) => setQuickAccLabel(e.target.value)}
                        placeholder="My Colab Account"
                        className="h-8 flex-1 rounded-md border border-hairline bg-surface px-2.5 text-xs text-ink"
                      />
                      <Button
                        variant="primary"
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
                            onNotify(
                              'ok',
                              locale === 'zh'
                                ? `账号记录 ${created.id} 已创建（真实 Colab 请继续完成 OAuth 授权）`
                                : `Account record ${created.id} created (complete OAuth for real Colab)`
                            );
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
            )}

            {justRegisteredColabId && (
              <div className="rounded-md border border-hairline bg-canvas p-3 space-y-2 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-medium text-ink">
                    {locale === 'zh'
                      ? `记录 ${justRegisteredColabId} 已创建 · 下一步：完成 OAuth 授权`
                      : `Record ${justRegisteredColabId} created · Next: OAuth authorization`}
                  </span>
                  <Badge tone="warn" mono={false}>
                    {locale === 'zh' ? '真实 Colab 需授权' : 'OAuth required'}
                  </Badge>
                </div>
                <p className="text-[11px] text-muted leading-relaxed">
                  {locale === 'zh'
                    ? 'Mock 预览模式下可直接启动任务；若使用真实 Google Colab，请在服务端终端运行以下命令完成 OAuth 授权后再刷新：'
                    : 'In mock mode you can launch immediately; for real Google Colab, run this CLI command on the server host:'}
                </p>
                <div className="flex items-center gap-2">
                  <code className="flex-1 truncate rounded border border-hairline bg-surface px-2.5 py-1.5 font-mono text-[11px] text-ink">
                    colab-casa accounts auth {justRegisteredColabId}
                  </code>
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => {
                      void navigator.clipboard?.writeText(
                        `colab-casa accounts auth ${justRegisteredColabId}`
                      );
                      setCopiedAuthCmd(true);
                      window.setTimeout(() => setCopiedAuthCmd(false), 2000);
                    }}
                  >
                    <Copy className="h-3.5 w-3.5" />
                    {copiedAuthCmd
                      ? locale === 'zh'
                        ? '已复制'
                        : 'Copied'
                      : locale === 'zh'
                        ? '复制命令'
                        : 'Copy'}
                  </Button>
                </div>
              </div>
            )}

            {selectedRecipe.requiresInput && (
              <div className="space-y-2.5 rounded-md border border-hairline bg-canvas p-3.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="flex items-center gap-1.5 text-xs font-medium text-ink">
                    <UploadSimple className="h-3.5 w-3.5 text-brand" />
                    {locale === 'zh' ? '上传输入文件' : 'Upload Input File'}
                  </span>
                  <Badge tone="neutral">{selectedRecipe.expectedInputName}</Badge>
                </div>
                <input
                  type="file"
                  disabled={uploadingFile}
                  onChange={async (e) => {
                    const f = e.target.files?.[0];
                    if (!f) return;
                    setUploadingFile(true);
                    try {
                      const art = await client.uploadStagedInput(f);
                      setInputArtifactId(art.id);
                      setUploadedFilename(`${art.filename} (${art.sha256.slice(0, 8)})`);
                      onNotify('ok', `Uploaded ${art.filename}`);
                    } catch (err) {
                      onNotify('danger', err instanceof Error ? err.message : String(err));
                    } finally {
                      setUploadingFile(false);
                    }
                  }}
                  className="block w-full text-xs text-muted file:mr-3 file:h-7 file:rounded-md file:border file:border-hairline file:bg-surface file:px-2.5 file:text-xs file:font-medium file:text-ink hover:file:bg-subtle file:cursor-pointer"
                />
                {uploadedFilename && (
                  <p className="flex items-center gap-1.5 font-mono text-[11px] text-ok">
                    <CheckCircle className="h-3.5 w-3.5 shrink-0" weight="fill" />
                    {uploadedFilename}
                  </p>
                )}
                <input
                  value={inputArtifactId}
                  onChange={(e) => {
                    setInputArtifactId(e.target.value);
                    setIdempotencyKey(`qs-${crypto.randomUUID().slice(0, 12)}`);
                  }}
                  placeholder={
                    locale === 'zh'
                      ? '或粘贴已上传的 Input Artifact ID'
                      : 'Or paste an existing Input Artifact ID'
                  }
                  className="h-8 w-full rounded-md border border-hairline bg-surface px-2.5 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                />
              </div>
            )}

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <label className="block space-y-1">
                <span className="block text-xs font-medium text-secondary">
                  {locale === 'zh' ? '目标加速器' : 'Accelerator'}
                </span>
                <div className="relative">
                  <select
                    value={accelerator}
                    onChange={(e) => setAccelerator(e.target.value)}
                    className="h-8 w-full appearance-none rounded-md border border-hairline bg-canvas pl-2.5 pr-8 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                  >
                    {['T4', 'L4', 'A100', 'G4', 'H100', 'CPU'].map((g) => (
                      <option key={g} value={g} disabled={blockedAccelerators.has(g)}>
                        {g}
                        {blockedAccelerators.has(g)
                          ? locale === 'zh'
                            ? ' (不兼容/显存不足)'
                            : ' (blocked)'
                          : ''}
                      </option>
                    ))}
                  </select>
                  <CaretDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                </div>
              </label>

              <label className="block space-y-1">
                <span className="flex items-center justify-between text-xs font-medium text-secondary">
                  <span>{locale === 'zh' ? 'CU 预算上限' : 'CU Budget Cap'}</span>
                  <span className="font-mono text-ink tabular">{maxCu.toFixed(1)} CU</span>
                </span>
                <input
                  type="range"
                  min={0.5}
                  max={20}
                  step={0.5}
                  value={maxCu}
                  onChange={(e) => setMaxCu(Number(e.target.value))}
                  className="mt-2.5 w-full accent-brand cursor-pointer"
                />
              </label>
            </div>
          </Card>

          <div className="xl:col-span-6">
            <A2UISurface
              surface={confirmSurface}
              busyActionId={launching ? 'wizard_launch' : null}
              onDataChange={() => {}}
              onAction={handleConfirmAction}
            />
          </div>
        </div>
      )}

      {/* STEP 3: Execution Progress & Artifacts */}
      {step === 3 && (
        <Card className="p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline pb-3.5">
            <div>
              <h2 className="text-sm font-semibold text-ink">
                {locale === 'zh' ? '任务执行状态与产物' : 'Execution Status & Artifacts'}
              </h2>
              <p className="mt-0.5 text-xs text-muted">
                {locale === 'zh'
                  ? '每 4 秒自动刷新任务状态与远端 GPU 释放审计结果。'
                  : 'Auto-polling job status and remote GPU cleanup audit every 4 seconds.'}
              </p>
            </div>
            <div className="flex items-center gap-2">
              <Button variant="secondary" onClick={() => setStep(1)}>
                <Plus className="h-3.5 w-3.5" />
                {locale === 'zh' ? '创建新任务' : 'New Task'}
              </Button>
              {trackedJob && (
                <Button variant="primary" onClick={() => onInspectJob(trackedJob.id)}>
                  <TerminalWindow className="h-3.5 w-3.5" />
                  {locale === 'zh' ? '查看日志与下载产物' : 'Open Logs & Artifacts'}
                </Button>
              )}
            </div>
          </div>

          {trackedJob ? (
            <div className="space-y-3">
              <div className="grid grid-cols-1 sm:grid-cols-4 gap-px overflow-hidden rounded-md border border-hairline bg-hairline">
                <div className="bg-canvas px-3.5 py-2.5">
                  <div className="text-[11px] text-muted">Job ID</div>
                  <div className="mt-1 font-mono text-xs font-semibold text-ink">
                    {trackedJob.id.slice(0, 12)}
                  </div>
                </div>
                <div className="bg-canvas px-3.5 py-2.5">
                  <div className="text-[11px] text-muted">
                    {locale === 'zh' ? '执行状态' : 'Status'}
                  </div>
                  <div className="mt-1">
                    <Badge tone={statusToTone(trackedJob.status)}>{trackedJob.status}</Badge>
                  </div>
                </div>
                <div className="bg-canvas px-3.5 py-2.5">
                  <div className="text-[11px] text-muted">
                    {locale === 'zh' ? 'GPU 释放状态' : 'Cleanup'}
                  </div>
                  <div className="mt-1">
                    <Badge tone={statusToTone(trackedJob.runtime_cleanup_state)}>
                      {trackedJob.runtime_cleanup_state}
                    </Badge>
                  </div>
                </div>
                <div className="bg-canvas px-3.5 py-2.5">
                  <div className="text-[11px] text-muted">
                    {locale === 'zh' ? '预估消耗' : 'Est. CU'}
                  </div>
                  <div className="mt-1 font-mono text-xs font-semibold text-ink tabular">
                    {trackedJob.estimated_cu.toFixed(3)} CU
                  </div>
                </div>
              </div>

              {trackedJob.error_message && (
                <div className="rounded-md border border-danger/30 bg-danger-soft px-3.5 py-2.5 text-xs text-danger">
                  <span className="font-mono font-semibold">{trackedJob.error_code}: </span>
                  <span>{trackedJob.error_message}</span>
                </div>
              )}
            </div>
          ) : (
            <div className="py-8 text-center text-xs text-muted">
              {locale === 'zh'
                ? '尚未从此步骤启动任务，请先在步骤 1–2 完成配置并确认启动。'
                : 'No job launched in this session yet. Complete steps 1–2 to submit a workload.'}
            </div>
          )}
        </Card>
      )}
    </div>
  );
};

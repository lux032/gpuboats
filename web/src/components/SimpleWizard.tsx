import React, { useMemo, useRef, useState } from 'react';
import { A2UISurface } from './A2UISurface';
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
} from '../lib/api';
import type { Locale } from '../lib/i18n';

interface RecipeCard {
  template: string;
  taskType: 'embedding' | 'rerank' | 'llm' | 'audio' | 'ocr';
  requiresInput: boolean;
  expectedInputName?: string;
  defaultModel: string;
  defaultQuant: 'fp16' | 'awq-4bit' | 'fp8';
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
    titleZh: 'Embedding 速度与显存实测（零输入即跑）',
    titleEn: 'Embedding Benchmark (Zero-Input)',
    descZh: '无需准备数据文件，一键在 Colab T4/L4 上实测多语言 Embedding 吞吐与显存',
    descEn: 'No input file required; benchmark multilingual embedding speed & VRAM.',
  },
  {
    template: 'embedding-batch',
    taskType: 'embedding',
    requiresInput: true,
    expectedInputName: 'input.jsonl',
    defaultModel: 'BAAI/bge-m3',
    defaultQuant: 'fp16',
    titleZh: '知识库向量化 (Embedding)',
    titleEn: 'Knowledge Base Embedding',
    descZh: '将文档/Markdown/JSONL 批量转为多语言向量，最省 CU（T4 即可）',
    descEn: 'Batch multilingual vectors from Markdown/JSONL on budget T4.',
  },
  {
    template: 'llm-batch-inference',
    taskType: 'llm',
    requiresInput: true,
    expectedInputName: 'prompts.jsonl',
    defaultModel: 'Qwen/Qwen3-8B-AWQ',
    defaultQuant: 'awq-4bit',
    titleZh: '开源大模型批量处理 (vLLM)',
    titleEn: 'Open LLM Batch Processing',
    descZh: '离线批量跑 Qwen 8B/32B/35B 摘要、翻译或清洗，跑完自动释放 GPU',
    descEn: 'Offline batched generation for Qwen/Llama with automatic GPU release.',
  },
  {
    template: 'llm-eval-arena',
    taskType: 'llm',
    requiresInput: true,
    expectedInputName: 'eval_prompts.jsonl',
    defaultModel: 'Qwen/Qwen3-8B-AWQ',
    defaultQuant: 'awq-4bit',
    titleZh: '双模型横向对比评测',
    titleEn: 'Side-by-Side Model Eval',
    descZh: '用同一批真实问题对比两个开源模型回答质量与速度，导出 Markdown 报告',
    descEn: 'Compare two open models on your own prompts and export Markdown.',
  },
  {
    template: 'whisper-transcription',
    taskType: 'audio',
    requiresInput: true,
    expectedInputName: 'audio.mp3',
    defaultModel: 'Systran/faster-whisper-large-v3',
    defaultQuant: 'fp16',
    titleZh: '播客/录音转字幕 (Whisper)',
    titleEn: 'Audio to Subtitles (Whisper)',
    descZh: '高速语音转文字，直接输出带时间戳的 JSONL 与 SRT 字幕文件',
    descEn: 'Fast GPU speech-to-text outputting JSONL + SRT subtitles.',
  },
  {
    template: 'ocr-pdf-parsing',
    taskType: 'ocr',
    requiresInput: true,
    expectedInputName: 'input.pdf',
    defaultModel: 'rapidocr-onnxruntime',
    defaultQuant: 'fp16',
    titleZh: '扫描 PDF 转 Markdown (OCR)',
    titleEn: 'PDF OCR to Markdown',
    descZh: '批量提取扫描版 PDF 文字与版面，导出干净 Markdown 文档',
    descEn: 'Extract text from scanned PDFs into clean Markdown.',
  },
];

interface Props {
  client: ApiClient;
  locale: Locale;
  accounts: AccountRecord[];
  presets: ModelPresetInfo[];
  recentJobs: JobRecord[];
  onNotify: (tone: 'ok' | 'danger', msg: string) => void;
  onRefresh: () => Promise<void>;
  onInspectJob: (jobId: string) => void;
}

export const SimpleWizard: React.FC<Props> = ({
  client,
  locale,
  accounts,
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
  const [quickAccLabel, setQuickAccLabel] = useState('Google AI Ultra');
  const [creatingAcc, setCreatingAcc] = useState(false);
  const [idempotencyKey, setIdempotencyKey] = useState<string>(
    () => `wizard-${crypto.randomUUID().slice(0, 12)}`
  );
  const [launching, setLaunching] = useState(false);
  const [createdJobId, setCreatedJobId] = useState<string | null>(null);

  const activeAccount = accountId || accounts[0]?.id || '';

  const invalidateEstimate = () => {
    reqSeqRef.current += 1;
    setEstimate(null);
    setIdempotencyKey(`wizard-${crypto.randomUUID().slice(0, 12)}`);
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
      surfaceId: 'simple_wizard_confirm',
      rootId: 'root',
      catalogVersion: 'colab-casa/v1',
      dataModel: {
        recipe: locale === 'zh' ? selectedRecipe.titleZh : selectedRecipe.titleEn,
        model: effectiveSummaryModel,
        gpu: accelerator,
        inputRef: inputArtifactId.trim() || (selectedRecipe.requiresInput ? '(未上传)' : '(无需输入)'),
        budget:
          locale === 'zh'
            ? `预估预算 ≤ ${maxCu} CU（以 Colab 实时扣费为准）`
            : `Est. preflight <= ${maxCu} CU (best-effort)`,
        account: activeAccount || '(未登记账号)',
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
                ? '启动前预检确认（A2UI 预估预算）'
                : 'Preflight Launch Confirmation',
          },
        },
        {
          id: 'badge',
          type: 'Badge',
          props: { label: 'A2UI v1.0', tone: 'signal' },
        },
        {
          id: 'kv',
          type: 'KeyValueTable',
          props: {
            rows: [
              { key: locale === 'zh' ? '场景配方' : 'Recipe', value: '$.recipe' },
              { key: locale === 'zh' ? '实际配置' : 'Config', value: '$.model' },
              { key: locale === 'zh' ? '算力卡型' : 'GPU', value: '$.gpu' },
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
            confirmMessage:
              locale === 'zh'
                ? `确认在 ${accelerator} 上启动 ${selectedRecipe.template}？（预估预检 ≤ ${maxCu} CU，实际扣费以 Google Colab 实时计费为准；完成后自动释放 GPU）`
                : `Launch ${selectedRecipe.template} on ${accelerator}? (Est. preflight <= ${maxCu} CU; actual billing is metered live by Colab.)`,
          },
        },
      ],
    });
    return proc.getSurface('simple_wizard_confirm')!;
  }, [locale, selectedRecipe, effectiveSummaryModel, accelerator, maxCu, activeAccount, inputArtifactId]);

  const handleConfirmAction = async (ev: A2UIActionEvent) => {
    if (ev.actionId !== 'wizard_launch') return;
    if (!activeAccount) {
      onNotify(
        'danger',
        locale === 'zh' ? '请先切换到专业模式登记一个算力账号' : 'Register an account first'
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
          ? `该配方需要输入文件 (${selectedRecipe.expectedInputName})，请填入已上传的 Input Artifact ID 或先体验“零输入即跑”配方`
          : `This recipe requires ${selectedRecipe.expectedInputName}; provide an Input Artifact ID first.`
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
      setIdempotencyKey(`wizard-${crypto.randomUUID().slice(0, 12)}`);
      setStep(3);
      onNotify('ok', `Job ${job.id.slice(0, 8)} queued on ${accelerator}`);
      await onRefresh();
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setLaunching(false);
    }
  };

  return (
    <div className="space-y-8">
      {/* Stepper Header */}
      <div className="rounded-2xl border border-hairline bg-surface p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <p className="font-mono text-[11px] uppercase tracking-widest text-signal">
            {locale === 'zh'
              ? '零门槛 3 步向导 · 跑完自动释放 GPU'
              : '3-Step Guided Wizard · Auto GPU Release'}
          </p>
          <h2 className="mt-1 font-serif text-2xl text-ink">
            {locale === 'zh'
              ? '把你的 Google AI 订阅 Colab 额度变成按需 GPU 加工厂'
              : 'Turn Your Google AI Colab Quota into an On-Demand GPU Factory'}
          </h2>
        </div>
        <div className="flex items-center gap-2 font-mono text-xs">
          {([1, 2, 3] as const).map((n) => (
            <button
              key={n}
              type="button"
              onClick={() => setStep(n)}
              className={`rounded-full px-3.5 py-1.5 border transition ${
                step === n
                  ? 'border-signal bg-signal text-white'
                  : 'border-hairline bg-canvas text-muted hover:text-ink'
              }`}
            >
              {n === 1
                ? locale === 'zh'
                  ? '1. 选模型与体检'
                  : '1. Model & Fit'
                : n === 2
                  ? locale === 'zh'
                    ? '2. 输入、预算与确认'
                    : '2. Input & Launch'
                  : locale === 'zh'
                    ? '3. 进度与下载'
                    : '3. Results'}
            </button>
          ))}
        </div>
      </div>

      {/* STEP 1: Recipe + VRAM & CU Estimator */}
      {step === 1 && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-7 space-y-3">
            <h3 className="font-mono text-xs uppercase tracking-wider text-muted">
              {locale === 'zh' ? '第一步：选择你要跑的任务配方' : 'Step 1: Choose a Recipe'}
            </h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {RECIPES.map((rec) => {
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
                    className={`text-left rounded-2xl border p-4 transition ${
                      active
                        ? 'border-signal bg-signal/5 ring-1 ring-signal/30'
                        : 'border-hairline bg-surface hover:border-ink/30'
                    }`}
                  >
                    <div className="font-semibold text-sm text-ink">
                      {locale === 'zh' ? rec.titleZh : rec.titleEn}
                    </div>
                    <p className="mt-1.5 text-xs text-muted leading-relaxed">
                      {locale === 'zh' ? rec.descZh : rec.descEn}
                    </p>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="lg:col-span-5 rounded-2xl border border-hairline bg-surface p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="font-mono text-xs uppercase tracking-wider text-ink">
                {locale === 'zh' ? '模型显存 & CU 体检器' : 'VRAM & CU Preflight'}
              </h3>
              <span className="font-mono text-[10px] text-muted">T4 / L4 / A100 / G4</span>
            </div>

            <div className="space-y-2.5">
              {selectedRecipe.template === 'whisper-transcription' ? (
                <label className="block text-xs text-muted">
                  {locale === 'zh' ? 'Whisper 模型尺寸' : 'Whisper Model Size'}
                  <select
                    value={whisperSize}
                    onChange={(e) => {
                      setWhisperSize(e.target.value);
                      invalidateEstimate();
                    }}
                    className="mt-1 w-full rounded-xl border border-hairline bg-canvas px-3 py-2 font-mono text-xs text-ink"
                  >
                    <option value="large-v3-turbo">large-v3-turbo (推荐)</option>
                    <option value="large-v3">large-v3</option>
                    <option value="medium">medium</option>
                    <option value="small">small</option>
                  </select>
                </label>
              ) : selectedRecipe.template === 'ocr-pdf-parsing' ? (
                <label className="block text-xs text-muted">
                  {locale === 'zh' ? 'OCR 渲染 DPI' : 'OCR Render DPI'}
                  <input
                    type="number"
                    min={72}
                    max={300}
                    value={ocrDpi}
                    onChange={(e) => {
                      setOcrDpi(Number(e.target.value) || 150);
                      invalidateEstimate();
                    }}
                    className="mt-1 w-full rounded-xl border border-hairline bg-canvas px-3 py-2 font-mono text-xs text-ink"
                  />
                </label>
              ) : (
                <>
                  <label className="block text-xs text-muted">
                    {selectedRecipe.template === 'llm-eval-arena'
                      ? locale === 'zh'
                        ? '候选模型 A (HF Model ID)'
                        : 'Model A (HF Model ID)'
                      : locale === 'zh'
                        ? 'Hugging Face 模型名或预置模型'
                        : 'HF Model ID or Preset'}
                    <input
                      value={modelId}
                      onChange={(e) => {
                        setModelId(e.target.value);
                        invalidateEstimate();
                      }}
                      list="casa-model-presets"
                      className="mt-1 w-full rounded-xl border border-hairline bg-canvas px-3 py-2 font-mono text-xs text-ink"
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
                    <label className="block text-xs text-muted">
                      {locale === 'zh' ? '候选模型 B (HF Model ID)' : 'Model B (HF Model ID)'}
                      <input
                        value={modelBId}
                        onChange={(e) => {
                          setModelBId(e.target.value);
                          invalidateEstimate();
                        }}
                        list="casa-model-presets"
                        className="mt-1 w-full rounded-xl border border-hairline bg-canvas px-3 py-2 font-mono text-xs text-ink"
                      />
                    </label>
                  )}
                </>
              )}

              <div className="grid grid-cols-2 gap-3">
                <label className="block text-xs text-muted">
                  {locale === 'zh' ? '量化精度' : 'Quantization'}
                  <select
                    value={quant}
                    onChange={(e) => {
                      setQuant(e.target.value);
                      invalidateEstimate();
                    }}
                    className="mt-1 w-full rounded-xl border border-hairline bg-canvas px-3 py-2 font-mono text-xs text-ink"
                  >
                    <option value="awq-4bit">AWQ 4-bit (省显存)</option>
                    <option value="fp8">FP8 (L4/G4/H100)</option>
                    <option value="fp16">FP16 (Embedding/标准)</option>
                    <option value="bf16">BF16 (L4/A100+)</option>
                  </select>
                </label>
                <label className="block text-xs text-muted">
                  {locale === 'zh' ? '预计运行时长 (分钟)' : 'Est. Minutes'}
                  <input
                    type="number"
                    min={5}
                    max={240}
                    value={minutes}
                    onChange={(e) => {
                      setMinutes(Number(e.target.value) || 20);
                      invalidateEstimate();
                    }}
                    className="mt-1 w-full rounded-xl border border-hairline bg-canvas px-3 py-2 font-mono text-xs text-ink"
                  />
                </label>
              </div>

              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={estimating}
                  onClick={() => void runEstimate()}
                  className="flex-1 rounded-xl border border-signal bg-signal/10 px-4 py-2 text-xs font-semibold text-signal hover:bg-signal/20 disabled:opacity-50"
                >
                  {estimating
                    ? locale === 'zh'
                      ? '体检中...'
                      : 'Checking...'
                    : locale === 'zh'
                      ? '立即体检显存与 CU'
                      : 'Check VRAM & CU'}
                </button>
                <button
                  type="button"
                  onClick={() => setStep(2)}
                  className="rounded-xl bg-signal px-4 py-2 text-xs font-semibold text-white"
                >
                  {locale === 'zh' ? '下一步 →' : 'Next →'}
                </button>
              </div>
            </div>

            {estimate && (
              <div className="rounded-xl border border-hairline bg-canvas p-3.5 space-y-2.5 text-xs">
                <div className="flex items-center justify-between font-mono">
                  <span className="text-muted">
                    {estimate.params_b}B · {estimate.quantization}
                  </span>
                  <span className="font-semibold text-ink">
                    ≈ {estimate.total_vram_gb} GB VRAM
                  </span>
                </div>
                {estimate.suggestion && (
                  <p className="text-danger text-[11px]">{estimate.suggestion}</p>
                )}
                <div className="space-y-1.5">
                  {estimate.accelerators.map((a) => (
                    <button
                      key={a.accelerator}
                      type="button"
                      disabled={a.status === 'oom' || a.status === 'incompatible_arch'}
                      onClick={() => setAccelerator(a.accelerator)}
                      className={`w-full flex items-center justify-between rounded-lg border px-2.5 py-1.5 font-mono text-[11px] transition ${
                        accelerator === a.accelerator
                          ? 'border-signal bg-signal/10 text-ink'
                          : 'border-hairline bg-surface text-muted'
                      } disabled:opacity-45`}
                    >
                      <span>
                        {a.accelerator} ({a.vram_gb}GB)
                      </span>
                      <span>
                        {a.status === 'recommended'
                          ? `★ ~${a.estimated_job_cu} CU`
                          : a.status === 'fits'
                            ? `OK · ~${a.estimated_job_cu} CU`
                            : a.status === 'incompatible_arch'
                              ? '架构不兼容'
                              : '显存不足'}
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* STEP 2: Input, Budget & A2UI Confirm */}
      {step === 2 && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-6 rounded-2xl border border-hairline bg-surface p-5 space-y-4">
            <h3 className="font-mono text-xs uppercase tracking-wider text-muted">
              {locale === 'zh'
                ? '第二步：选择账号、输入文件与预估预算'
                : 'Step 2: Account, Input & Preflight Budget'}
            </h3>
            <label className="block text-xs text-muted">
              {locale === 'zh' ? '执行账号' : 'Compute Account'}
              <select
                value={activeAccount}
                onChange={(e) => setAccountId(e.target.value)}
                className="mt-1 w-full rounded-xl border border-hairline bg-canvas px-3 py-2 font-mono text-xs text-ink"
              >
                {accounts.length === 0 ? (
                  <option value="">
                    {locale === 'zh' ? '暂无账号（请切到专业模式登记）' : 'No accounts yet'}
                  </option>
                ) : (
                  accounts.map((a) => (
                    <option key={a.id} value={a.id}>
                      {a.id} ({a.provider}) — {a.label}
                    </option>
                  ))
                )}
              </select>
            </label>

            {accounts.length === 0 && (
              <div className="rounded-xl border border-signal/30 bg-signal/5 p-3.5 space-y-2.5">
                <p className="text-xs font-medium text-ink">
                  {locale === 'zh'
                    ? '还没有登记算力账号？一步快捷登记：'
                    : 'No account yet? Quick-register one right here:'}
                </p>
                <div className="flex flex-col sm:flex-row gap-2">
                  <input
                    value={quickAccId}
                    onChange={(e) => setQuickAccId(e.target.value)}
                    placeholder="my-colab"
                    className="rounded-lg border border-hairline bg-canvas px-2.5 py-1.5 font-mono text-xs text-ink"
                  />
                  <input
                    value={quickAccLabel}
                    onChange={(e) => setQuickAccLabel(e.target.value)}
                    placeholder="Google AI Ultra"
                    className="flex-1 rounded-lg border border-hairline bg-canvas px-2.5 py-1.5 text-xs text-ink"
                  />
                  <button
                    type="button"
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
                        onNotify('ok', `Account ${created.id} registered`);
                        await onRefresh();
                      } catch (err) {
                        onNotify('danger', err instanceof Error ? err.message : String(err));
                      } finally {
                        setCreatingAcc(false);
                      }
                    }}
                    className="rounded-lg bg-signal px-3 py-1.5 text-xs font-semibold text-white disabled:opacity-50"
                  >
                    {creatingAcc
                      ? '...'
                      : locale === 'zh'
                        ? '+ 快捷登记'
                        : '+ Quick Register'}
                  </button>
                </div>
              </div>
            )}

            {selectedRecipe.requiresInput && (
              <div className="space-y-2 rounded-xl border border-hairline bg-canvas p-3.5">
                <label className="block text-xs font-medium text-ink">
                  {locale === 'zh'
                    ? `上传输入文件（推荐文件名：${selectedRecipe.expectedInputName}）`
                    : `Upload Input File (expected: ${selectedRecipe.expectedInputName})`}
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
                    className="mt-1.5 block w-full text-xs text-muted file:mr-3 file:rounded-lg file:border-0 file:bg-signal/10 file:px-3 file:py-1.5 file:font-medium file:text-signal"
                  />
                </label>
                {uploadedFilename && (
                  <p className="font-mono text-[11px] text-ok">
                    ✓ {uploadedFilename}
                  </p>
                )}
                <input
                  value={inputArtifactId}
                  onChange={(e) => {
                    setInputArtifactId(e.target.value);
                    setIdempotencyKey(`wizard-${crypto.randomUUID().slice(0, 12)}`);
                  }}
                  placeholder="Or paste existing Artifact / Upload ID"
                  className="w-full rounded-lg border border-hairline bg-surface px-2.5 py-1.5 font-mono text-[11px] text-ink"
                />
              </div>
            )}

            <div className="grid grid-cols-2 gap-3">
              <label className="block text-xs text-muted">
                {locale === 'zh' ? 'GPU 卡型' : 'Accelerator'}
                <select
                  value={accelerator}
                  onChange={(e) => setAccelerator(e.target.value)}
                  className="mt-1 w-full rounded-xl border border-hairline bg-canvas px-3 py-2 font-mono text-xs text-ink"
                >
                  {['T4', 'L4', 'A100', 'G4', 'H100', 'CPU'].map((g) => (
                    <option key={g} value={g} disabled={blockedAccelerators.has(g)}>
                      {g}
                      {blockedAccelerators.has(g) ? ' (不兼容/显存不足)' : ''}
                    </option>
                  ))}
                </select>
              </label>
              <label className="block text-xs text-muted">
                {locale === 'zh'
                  ? `预估预算阈值 (${maxCu} CU)`
                  : `Preflight Budget (${maxCu} CU)`}
                <input
                  type="range"
                  min={0.5}
                  max={20}
                  step={0.5}
                  value={maxCu}
                  onChange={(e) => setMaxCu(Number(e.target.value))}
                  className="mt-3 w-full accent-signal"
                />
              </label>
            </div>
          </div>

          <div className="lg:col-span-6 rounded-2xl border border-hairline bg-surface p-5">
            <A2UISurface
              surface={confirmSurface}
              busyActionId={launching ? 'wizard_launch' : null}
              onDataChange={() => {}}
              onAction={handleConfirmAction}
            />
          </div>
        </div>
      )}

      {/* STEP 3: Status & Download */}
      {step === 3 && (
        <div className="rounded-2xl border border-hairline bg-surface p-6 space-y-4">
          <h3 className="font-mono text-xs uppercase tracking-wider text-muted">
            {locale === 'zh' ? '第三步：任务执行状态与成果下载' : 'Step 3: Live Progress & Downloads'}
          </h3>
          {recentJobs.length === 0 ? (
            <p className="text-sm text-muted">
              {locale === 'zh' ? '还没有提交任务，返回第 1 步开始吧。' : 'No jobs yet.'}
            </p>
          ) : (
            <div className="divide-y divide-hairline">
              {recentJobs.slice(0, 5).map((j) => (
                <div
                  key={j.id}
                  className={`py-3 flex flex-wrap items-center justify-between gap-3 ${
                    j.id === createdJobId ? 'bg-signal/5 -mx-3 px-3 rounded-xl' : ''
                  }`}
                >
                  <div>
                    <span className="font-mono text-xs font-semibold text-ink">
                      {j.template_name ?? 'custom'} · {j.id.slice(0, 8)}
                    </span>
                    <span className="ml-2 font-mono text-[11px] text-muted">
                      {j.status} / cleanup: {j.runtime_cleanup_state}
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => onInspectJob(j.id)}
                    className="rounded-lg border border-hairline px-3 py-1 text-xs font-medium text-ink hover:bg-subtle"
                  >
                    {locale === 'zh' ? '查看日志与下载成果' : 'Logs & Download'}
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
};

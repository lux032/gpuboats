import {
  ArrowCounterClockwise,
  CaretDown,
  CircleNotch,
  DownloadSimple,
  Image as ImageIcon,
  Lightning,
  MoonStars,
  PaperPlaneTilt,
  Play,
  Plus,
  SlidersHorizontal,
  Sparkle,
  Trash,
  UploadSimple,
  X,
} from '@phosphor-icons/react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect, useMemo, useRef, useState } from 'react';
import {
  type AccountRecord,
  type ApiClient,
  type ImageGenerationAssetRecord,
  type ImageGenerationRecord,
  type ImagePresetInfo,
  type ModelEndpointRecord,
  type ProviderInfo,
} from '../lib/api';
import { providerSupportsEndpoints } from '../lib/billing';
import {
  formatEndpointPauseReason,
  formatEndpointState,
  type Locale,
} from '../lib/i18n';
import { useFocusTrap } from '../lib/useFocusTrap';
import { Badge, Button, Card, EmptyState } from './ui/primitives';

interface ImageStudioViewProps {
  client: ApiClient;
  locale: Locale;
  canManageEndpoints: boolean;
  accounts: AccountRecord[];
  providers: ProviderInfo[];
  endpoints: ModelEndpointRecord[];
  onNotify: (tone: 'ok' | 'danger', message: string) => void;
  onRefresh: () => Promise<void>;
}

const ASPECT_OPTIONS = [
  { id: '896x1152', zh: '竖图 896×1152', en: 'Portrait 896×1152' },
  { id: '1024x1024', zh: '方图 1024×1024', en: 'Square 1024×1024' },
  { id: '1152x896', zh: '横图 1152×896', en: 'Landscape 1152×896' },
  { id: '832x1216', zh: '立绘 832×1216', en: 'Tall 832×1216' },
] as const;

const PAGE_SIZE = 24;
const MAX_SAFE_SEED_BIGINT = BigInt(Number.MAX_SAFE_INTEGER);
const MAX_CONCURRENT_IMAGE_FETCHES = 4;
let activeImageFetches = 0;
const imageFetchWaiters: Array<() => void> = [];

async function withImageFetchSlot<T>(signal: AbortSignal, fn: () => Promise<T>): Promise<T> {
  if (signal.aborted) {
    throw new DOMException('Aborted', 'AbortError');
  }
  if (activeImageFetches >= MAX_CONCURRENT_IMAGE_FETCHES) {
    await new Promise<void>((resolve, reject) => {
      const onWake = () => {
        signal.removeEventListener('abort', onAbort);
        resolve();
      };
      const onAbort = () => {
        const idx = imageFetchWaiters.indexOf(onWake);
        if (idx >= 0) imageFetchWaiters.splice(idx, 1);
        reject(new DOMException('Aborted', 'AbortError'));
      };
      signal.addEventListener('abort', onAbort, { once: true });
      imageFetchWaiters.push(onWake);
    });
  }
  if (signal.aborted) {
    throw new DOMException('Aborted', 'AbortError');
  }
  activeImageFetches += 1;
  try {
    return await fn();
  } finally {
    activeImageFetches = Math.max(0, activeImageFetches - 1);
    const next = imageFetchWaiters.shift();
    if (next) next();
  }
}

function AuthStudioImage({
  client,
  url,
  alt,
  className,
  eager = false,
}: {
  client: ApiClient;
  url: string;
  alt: string;
  className?: string;
  eager?: boolean;
}) {
  const holderRef = useRef<HTMLDivElement | null>(null);
  const [inView, setInView] = useState(eager);
  const [blobUrl, setBlobUrl] = useState<string | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    if (eager || inView) return;
    const node = holderRef.current;
    if (!node || typeof IntersectionObserver === 'undefined') {
      setInView(true);
      return;
    }
    const obs = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          setInView(true);
          obs.disconnect();
        }
      },
      { rootMargin: '200px' }
    );
    obs.observe(node);
    return () => obs.disconnect();
  }, [eager, inView]);

  useEffect(() => {
    if (!inView) return;
    const controller = new AbortController();
    let objectUrl: string | null = null;
    setFailed(false);
    setBlobUrl(null);
    withImageFetchSlot(controller.signal, () =>
      client.fetchImageStudioAssetBlob(url, controller.signal)
    )
      .then((blob) => {
        if (controller.signal.aborted) return;
        objectUrl = URL.createObjectURL(blob);
        setBlobUrl(objectUrl);
      })
      .catch((err) => {
        if (controller.signal.aborted) return;
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setFailed(true);
      });
    return () => {
      controller.abort();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [client, url, inView]);

  if (failed) {
    return (
      <div
        ref={holderRef}
        className={`flex items-center justify-center bg-subtle text-xs text-muted ${className ?? ''}`}
      >
        Image unavailable
      </div>
    );
  }
  if (!blobUrl) {
    return <div ref={holderRef} className={`animate-pulse bg-subtle ${className ?? ''}`} />;
  }
  return <img src={blobUrl} alt={alt} className={className} loading="lazy" />;
}

function stateTone(state: string) {
  if (state === 'warm') return 'ok' as const;
  if (state === 'hunting' || state === 'warming' || state === 'draining' || state === 'stopping') {
    return 'warn' as const;
  }
  if (state === 'error') return 'danger' as const;
  return 'neutral' as const;
}

export function ImageStudioView({
  client,
  locale,
  canManageEndpoints,
  accounts,
  providers,
  endpoints,
  onNotify,
  onRefresh,
}: ImageStudioViewProps) {
  const queryClient = useQueryClient();
  const isZh = locale === 'zh';

  const imageEndpoints = useMemo(
    () => endpoints.filter((e) => e.capability === 'image'),
    [endpoints]
  );

  const [selectedEndpointId, setSelectedEndpointId] = useState<string>('');
  useEffect(() => {
    if (
      (!selectedEndpointId || !imageEndpoints.some((e) => e.id === selectedEndpointId)) &&
      imageEndpoints.length > 0
    ) {
      setSelectedEndpointId(imageEndpoints[0].id);
    }
  }, [imageEndpoints, selectedEndpointId]);

  const baseActiveEndpoint = useMemo(
    () => imageEndpoints.find((e) => e.id === selectedEndpointId) ?? null,
    [imageEndpoints, selectedEndpointId]
  );

  // Deduplicated endpoint-only polling while hunting/warming/draining (never overlaps or
  // triggers unrelated whole-console refreshes).
  const isTransitionalState = Boolean(
    baseActiveEndpoint && ['hunting', 'warming', 'draining'].includes(baseActiveEndpoint.state)
  );
  const liveEndpointPollQ = useQuery({
    queryKey: ['image-studio-endpoint-poll', selectedEndpointId],
    queryFn: async () => {
      const all = await client.listEndpoints();
      return all.find((e) => e.id === selectedEndpointId) ?? null;
    },
    enabled: Boolean(selectedEndpointId) && isTransitionalState,
    refetchInterval: isTransitionalState ? 3000 : false,
    refetchIntervalInBackground: false,
  });

  const activeEndpoint = liveEndpointPollQ.data ?? baseActiveEndpoint;
  const lastPolledStateRef = useRef<string | null>(null);
  useEffect(() => {
    const polled = liveEndpointPollQ.data;
    if (!polled) return;
    if (lastPolledStateRef.current !== null && lastPolledStateRef.current !== polled.state) {
      void onRefresh();
    }
    lastPolledStateRef.current = polled.state;
  }, [liveEndpointPollQ.data, onRefresh]);

  const presetsQ = useQuery({
    queryKey: ['image-presets'],
    queryFn: () => client.listImagePresets(),
    staleTime: 60_000,
  });
  const presets: ImagePresetInfo[] = presetsQ.data ?? [];

  const [galleryPage, setGalleryPage] = useState(0);
  useEffect(() => {
    setGalleryPage(0);
  }, [selectedEndpointId]);

  const galleryQ = useQuery({
    queryKey: ['image-studio-generations', selectedEndpointId || 'all', galleryPage],
    queryFn: () =>
      client.listImageStudioGenerations({
        endpoint_id: selectedEndpointId || undefined,
        limit: PAGE_SIZE + 1,
        offset: galleryPage * PAGE_SIZE,
      }),
  });
  const rawGenerations = galleryQ.data ?? [];
  const hasMoreGallery = rawGenerations.length > PAGE_SIZE;
  const generations = hasMoreGallery ? rawGenerations.slice(0, PAGE_SIZE) : rawGenerations;

  // Composer state
  const [presetId, setPresetId] = useState('wai-anima');
  const [prompt, setPrompt] = useState('');
  const [negativePrompt, setNegativePrompt] = useState('');
  const [size, setSize] = useState('896x1152');
  const [batchSize, setBatchSize] = useState(1);
  const [seedInput, setSeedInput] = useState('');
  const [stepsInput, setStepsInput] = useState('');
  const [cfgInput, setCfgInput] = useState('');
  const [advancedOpen, setAdvancedOpen] = useState(false);

  // Reference image (img2img / Qwen instruction edit)
  const [refFile, setRefFile] = useState<File | null>(null);
  const [refPreviewUrl, setRefPreviewUrl] = useState<string | null>(null);
  const [pendingRefHint, setPendingRefHint] = useState<{
    mode: 'img2img' | 'edit';
    shaPrefix: string | null;
  } | null>(null);
  const [editMode, setEditMode] = useState<'img2img' | 'edit'>('img2img');
  const [denoise, setDenoise] = useState(0.65);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const selectedPreset = useMemo(
    () => presets.find((p) => p.id === presetId) ?? null,
    [presets, presetId]
  );
  const supportsInstructionEdit = Boolean(selectedPreset?.supported_modes.includes('edit'));

  useEffect(() => {
    if (!supportsInstructionEdit && editMode === 'edit') {
      setEditMode('img2img');
    }
  }, [supportsInstructionEdit, editMode]);

  useEffect(() => {
    if (!refFile) {
      setRefPreviewUrl(null);
      return;
    }
    setPendingRefHint(null);
    const url = URL.createObjectURL(refFile);
    setRefPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [refFile]);

  // Quick-create studio endpoint state
  const [quickCreating, setQuickCreating] = useState(false);
  const [gpuBusy, setGpuBusy] = useState(false);
  const [generating, setGenerating] = useState(false);

  // Lightbox inspection & batch delete confirmation state
  const [lightbox, setLightbox] = useState<{
    gen: ImageGenerationRecord;
    asset: ImageGenerationAssetRecord;
  } | null>(null);
  const [pendingDeleteGen, setPendingDeleteGen] = useState<ImageGenerationRecord | null>(null);
  const [deletingGen, setDeletingGen] = useState(false);

  const lightboxRef = useRef<HTMLDivElement | null>(null);
  const deleteDialogRef = useRef<HTMLDivElement | null>(null);
  useFocusTrap(lightboxRef, Boolean(lightbox) && !pendingDeleteGen);
  useFocusTrap(deleteDialogRef, Boolean(pendingDeleteGen));

  useEffect(() => {
    if (!lightbox && !pendingDeleteGen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (pendingDeleteGen) {
          setPendingDeleteGen(null);
        } else if (lightbox) {
          setLightbox(null);
        }
      }
    };
    document.addEventListener('keydown', onKeyDown);
    return () => document.removeEventListener('keydown', onKeyDown);
  }, [lightbox, pendingDeleteGen]);

  const endpointCapableAccounts = useMemo(
    () =>
      accounts.filter((a) => {
        if (a.status !== 'active' || !providerSupportsEndpoints(a.provider, providers)) {
          return false;
        }
        const pInfo = providers.find((p) => p.name === a.provider);
        const gpuAccs = (pInfo?.accelerators ?? []).filter((x) => x.toUpperCase() !== 'CPU');
        return gpuAccs.length > 0;
      }),
    [accounts, providers]
  );

  const handleQuickCreateStudio = async () => {
    const acc =
      endpointCapableAccounts.find((a) => a.provider === 'colab') ?? endpointCapableAccounts[0];
    if (!acc) {
      onNotify(
        'danger',
        isZh
          ? '请先在「算力平台」接入已激活的 GPU 常驻端点账号（如 Google Colab / SSH / RunPod）'
          : 'Connect an active GPU endpoint-capable account first.'
      );
      return;
    }
    const pInfo = providers.find((p) => p.name === acc.provider);
    const advertisedGpus = (pInfo?.accelerators ?? [])
      .map((a) => a.toUpperCase())
      .filter((a) => a !== 'CPU');
    const preferredOrder = ['L4', 'A100', 'T4', 'G4', 'H100'];
    const orderedGpus = [
      ...preferredOrder.filter((g) => advertisedGpus.includes(g)),
      ...advertisedGpus.filter((g) => !preferredOrder.includes(g)),
    ];
    const primaryAcc = orderedGpus[0];
    if (!primaryAcc) {
      onNotify(
        'danger',
        isZh ? '该账号对应平台未提供可用的 GPU 型号' : 'Selected provider advertises no GPU tiers.'
      );
      return;
    }
    const supportsHighMem = Boolean(pInfo?.supports_high_mem || acc.provider === 'colab');
    const ladder = orderedGpus.slice(0, 3).map((gpu) => ({
      accelerator: gpu,
      high_mem: supportsHighMem && gpu === 'A100',
    }));

    setQuickCreating(true);
    try {
      const slug = `img-studio-${Date.now().toString(36).slice(-4)}`;
      const created = await client.createEndpoint({
        id: slug,
        name: isZh ? '开源极简画室 (抢卡)' : 'Image Studio (Hunter)',
        capability: 'image',
        engine: 'comfyui',
        account_id: acc.id,
        model_name: 'wai-anima',
        quantization: 'auto',
        accelerator: primaryAcc,
        accelerator_fallback: ladder,
        hunting_config: {
          enabled: true,
          inter_tier_cooldown_seconds: 5,
          round_backoff_seconds: [60, 120, 180],
          max_duration_seconds: 3600,
        },
        lifecycle_mode: 'scale_to_zero',
        idle_ttl_seconds: 900,
        max_session_seconds: 3600,
        max_daily_cu: 25.0,
      });
      await onRefresh();
      setSelectedEndpointId(created.id);
      const ladderLabel = ladder
        .map((t) => `${t.accelerator}${t.high_mem ? '(HM)' : ''}`)
        .join(' → ');
      onNotify(
        'ok',
        isZh
          ? `画室端点 ${created.id} 已就绪（账号 ${acc.id}，抢卡链 ${ladderLabel}）`
          : `Created studio endpoint ${created.id} on ${acc.id} (${ladderLabel}).`
      );
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setQuickCreating(false);
    }
  };

  const handleWakeOrHunt = async () => {
    if (!activeEndpoint) return;
    setGpuBusy(true);
    try {
      const updated = await client.wakeEndpoint(activeEndpoint.id);
      await onRefresh();
      onNotify(
        'ok',
        updated.state === 'hunting'
          ? isZh
            ? '当前卡紧缺，已进入后台蹲卡模式（期间 0 CU）'
            : 'GPUs busy — entered background hunting mode (0 CU while hunting).'
          : isZh
            ? `已抢到 ${updated.active_accelerator || updated.accelerator}，画室就绪！`
            : `Acquired ${updated.active_accelerator || updated.accelerator} — studio is warm!`
      );
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setGpuBusy(false);
    }
  };

  const handleSleepOrCancel = async () => {
    if (!activeEndpoint) return;
    setGpuBusy(true);
    try {
      await client.sleepEndpoint(activeEndpoint.id);
      await onRefresh();
      onNotify(
        'ok',
        activeEndpoint.state === 'hunting'
          ? isZh
            ? '已取消后台蹲卡（0 CU）'
            : 'Cancelled GPU hunting (0 CU).'
          : isZh
            ? '已释放 GPU 并休眠回 0 CU，历史画廊永久保留'
            : 'GPU released to 0 CU. Gallery history remains saved.'
      );
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setGpuBusy(false);
    }
  };

  const handleGenerate = async () => {
    if (!activeEndpoint) {
      onNotify('danger', isZh ? '请先选择或创建一个画室端点' : 'Create or select an image endpoint first.');
      return;
    }
    const cleanPrompt = prompt.trim();
    if (!cleanPrompt) return;
    if (pendingRefHint && !refFile) {
      onNotify(
        'danger',
        isZh
          ? `当前复刻的是 ${pendingRefHint.mode} 记录，请先上传原参考底图（SHA256 前缀 ${pendingRefHint.shaPrefix ?? '未知'}），或清除提示改为文生图`
          : `Reused ${pendingRefHint.mode} settings require attaching the reference image (SHA256 ${pendingRefHint.shaPrefix ?? 'unknown'}) or clearing the notice to run txt2img.`
      );
      return;
    }
    let parsedSeed: number | undefined;
    const rawSeed = seedInput.trim();
    if (rawSeed) {
      if (!/^\d+$/.test(rawSeed)) {
        onNotify(
          'danger',
          isZh ? 'Seed 必须是非负整数' : 'Seed must be a non-negative integer.'
        );
        return;
      }
      const bigSeed = BigInt(rawSeed);
      if (bigSeed > MAX_SAFE_SEED_BIGINT) {
        onNotify(
          'danger',
          isZh
            ? `Seed 超出浏览器精确整数上限 (${Number.MAX_SAFE_INTEGER})`
            : `Seed exceeds maximum safe integer (${Number.MAX_SAFE_INTEGER}).`
        );
        return;
      }
      parsedSeed = Number(bigSeed);
    }
    const parsedSteps = stepsInput.trim() ? Number(stepsInput.trim()) : undefined;
    const parsedCfg = cfgInput.trim() ? Number(cfgInput.trim()) : undefined;

    setGenerating(true);
    try {

      if (refFile) {
        const form = new FormData();
        form.append('image', refFile);
        form.append('prompt', cleanPrompt);
        form.append('model', presetId);
        form.append('mode', supportsInstructionEdit ? editMode : 'img2img');
        form.append('n', String(batchSize));
        form.append('size', size);
        form.append('denoise', String(denoise));
        form.append('response_format', 'url');
        if (negativePrompt.trim()) form.append('negative_prompt', negativePrompt.trim());
        if (parsedSeed !== undefined && Number.isFinite(parsedSeed)) {
          form.append('seed', String(parsedSeed));
        }
        if (parsedSteps !== undefined && Number.isFinite(parsedSteps)) {
          form.append('steps', String(parsedSteps));
        }
        if (parsedCfg !== undefined && Number.isFinite(parsedCfg)) {
          form.append('cfg', String(parsedCfg));
        }
        await client.invokeEndpointImageEdit(activeEndpoint.id, form);
      } else {
        await client.invokeEndpointImageGeneration(activeEndpoint.id, {
          model: presetId,
          prompt: cleanPrompt,
          negative_prompt: negativePrompt.trim() || undefined,
          n: batchSize,
          size,
          steps: parsedSteps !== undefined && Number.isFinite(parsedSteps) ? parsedSteps : undefined,
          cfg: parsedCfg !== undefined && Number.isFinite(parsedCfg) ? parsedCfg : undefined,
          seed: parsedSeed !== undefined && Number.isFinite(parsedSeed) ? parsedSeed : undefined,
          response_format: 'url',
          wait: true,
        });
      }
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ['image-studio-generations'] }),
        onRefresh(),
      ]);
      onNotify('ok', isZh ? '出图完成并已自动归档至永久画廊' : 'Images generated and archived to gallery.');
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setGenerating(false);
    }
  };

  const handleReuseSettings = (gen: ImageGenerationRecord, asset: ImageGenerationAssetRecord) => {
    setPresetId(gen.preset_id);
    setPrompt(gen.prompt);
    setNegativePrompt(gen.negative_prompt);
    setSize(`${gen.width}x${gen.height}`);
    setSeedInput(String(asset.seed));
    setStepsInput(String(gen.steps));
    setCfgInput(String(gen.cfg));
    setBatchSize(Math.max(1, Math.min(4, gen.batch_size || 1)));
    setDenoise(Math.max(0.1, Math.min(1.0, gen.denoise || 0.65)));
    setRefFile(null);
    if (gen.mode === 'txt2img') {
      setPendingRefHint(null);
      onNotify('ok', isZh ? '已复刻文生图参数（已清除旧底图）' : 'Loaded txt2img settings and cleared previous reference.');
    } else {
      setEditMode(gen.mode);
      setPendingRefHint({
        mode: gen.mode,
        shaPrefix: gen.reference_sha256 ? gen.reference_sha256.slice(0, 12) : null,
      });
      onNotify(
        'ok',
        isZh
          ? `已复刻 ${gen.mode} 参数，请上传原参考底图后生成`
          : `Loaded ${gen.mode} settings — attach the reference image before generating.`
      );
    }
    setLightbox(null);
  };

  const handleUseAsReference = async (
    gen: ImageGenerationRecord,
    asset: ImageGenerationAssetRecord
  ) => {
    try {
      const blob = await client.fetchImageStudioAssetBlob(asset.url);
      const file = new File([blob], `${gen.id}_${asset.index}.png`, { type: 'image/png' });
      setRefFile(file);
      setLightbox(null);
      onNotify(
        'ok',
        isZh
          ? '已设为底图（可调节重绘幅度，或切到 Qwen-Image 2.1 进行指令换装修图）'
          : 'Loaded image as reference for img2img or Qwen-Image edit.'
      );
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    }
  };

  const handleDownloadAsset = async (
    gen: ImageGenerationRecord,
    asset: ImageGenerationAssetRecord
  ) => {
    try {
      const blob = await client.fetchImageStudioAssetBlob(asset.url);
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${gen.preset_id}_${gen.id}_${asset.seed}.png`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    }
  };

  const handleConfirmDeleteGeneration = async () => {
    if (!pendingDeleteGen) return;
    const target = pendingDeleteGen;
    setDeletingGen(true);
    try {
      await client.deleteImageStudioGeneration(target.id);
      if (lightbox?.gen.id === target.id) setLightbox(null);
      setPendingDeleteGen(null);
      await queryClient.invalidateQueries({ queryKey: ['image-studio-generations'] });
      onNotify(
        'ok',
        target.images.length > 1
          ? isZh
            ? `已删除整批 ${target.images.length} 张图片与对象存储文件`
            : `Deleted batch of ${target.images.length} images from gallery and object store.`
          : isZh
            ? '已从画廊与对象存储删除'
            : 'Deleted from gallery and artifact store.'
      );
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setDeletingGen(false);
    }
  };

  return (
    <div className="space-y-5">
      {/* Top GPU Hunter & Keep-Alive Bar */}
      <Card className="p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2.5 min-w-0">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-brand-soft text-brand shrink-0">
              <Sparkle className="h-5 w-5" weight="fill" />
            </div>
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                {imageEndpoints.length > 0 ? (
                  <select
                    aria-label="Image Studio Endpoint"
                    value={selectedEndpointId}
                    onChange={(e) => setSelectedEndpointId(e.target.value)}
                    className="h-8 rounded-lg border border-hairline bg-canvas px-2.5 font-mono text-xs font-semibold text-ink focus:border-brand focus:outline-none"
                  >
                    {imageEndpoints.map((ep) => (
                      <option key={ep.id} value={ep.id}>
                        {ep.name} ({ep.id})
                      </option>
                    ))}
                  </select>
                ) : (
                  <span className="text-sm font-semibold text-ink">
                    {isZh ? '极简开源生图画室' : 'Open-Source Image Studio'}
                  </span>
                )}
                {activeEndpoint && (
                  <>
                    <Badge tone={stateTone(activeEndpoint.state)} mono={false}>
                      {formatEndpointState(activeEndpoint.state, locale)}
                    </Badge>
                    <Badge tone="neutral">
                      {activeEndpoint.active_accelerator &&
                      activeEndpoint.active_accelerator !== activeEndpoint.accelerator
                        ? `${activeEndpoint.accelerator} → ${activeEndpoint.active_accelerator}`
                        : activeEndpoint.active_accelerator || activeEndpoint.accelerator}
                      {activeEndpoint.active_high_mem ? ' (HM)' : ''}
                    </Badge>
                    <span className="font-mono text-xs text-muted tabular">
                      {activeEndpoint.daily_estimated_cu.toFixed(2)} /{' '}
                      {activeEndpoint.max_daily_cu.toFixed(1)} CU
                    </span>
                  </>
                )}
              </div>
              <p className="mt-0.5 text-xs text-muted truncate">
                {activeEndpoint?.state === 'hunting' && activeEndpoint.hunting_status_detail
                  ? activeEndpoint.hunting_status_detail
                  : activeEndpoint?.pause_reason
                    ? formatEndpointPauseReason(activeEndpoint.pause_reason, locale)
                    : isZh
                      ? '单张热卡按需热切 4 款模型（无节点图 · 纯环回安全通信 · 关机后画廊永久保留）'
                      : 'Hot-swap 4 open-source models on one warm GPU (zero node graph, loopback-only, persistent gallery).'}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {canManageEndpoints && imageEndpoints.length === 0 && (
              <Button
                variant="primary"
                size="sm"
                disabled={quickCreating}
                onClick={() => void handleQuickCreateStudio()}
              >
                {quickCreating ? (
                  <CircleNotch className="h-4 w-4 animate-spin" />
                ) : (
                  <Plus className="h-4 w-4" />
                )}
                {isZh ? '一键创建抢卡画室端点' : 'Create Studio Endpoint'}
              </Button>
            )}
            {activeEndpoint &&
              activeEndpoint.state !== 'warm' &&
              activeEndpoint.state !== 'hunting' && (
                <Button
                  variant="primary"
                  size="sm"
                  disabled={gpuBusy || activeEndpoint.state === 'warming'}
                  onClick={() => void handleWakeOrHunt()}
                >
                  {gpuBusy || activeEndpoint.state === 'warming' ? (
                    <CircleNotch className="h-4 w-4 animate-spin" />
                  ) : (
                    <Play className="h-4 w-4" weight="fill" />
                  )}
                  {activeEndpoint.hunting_config?.enabled
                    ? isZh
                      ? '抢卡启动'
                      : 'Grab GPU'
                    : isZh
                      ? '启动画室'
                      : 'Wake Studio'}
                </Button>
              )}
            {activeEndpoint &&
              (activeEndpoint.state === 'warm' || activeEndpoint.state === 'hunting') &&
              canManageEndpoints && (
                <Button
                  variant="secondary"
                  size="sm"
                  disabled={gpuBusy}
                  onClick={() => void handleSleepOrCancel()}
                >
                  <MoonStars className="h-4 w-4" />
                  {activeEndpoint.state === 'hunting'
                    ? isZh
                      ? '取消蹲卡 (0 CU)'
                      : 'Cancel Hunt'
                    : isZh
                      ? '关机停费 (0 CU)'
                      : 'Sleep GPU'}
                </Button>
              )}
          </div>
        </div>
      </Card>

      {/* Prompt-First Composer (Zero Node Graphs) */}
      <Card className="p-4 space-y-3.5">
        {/* 4 Curated Model Preset Pills */}
        <div className="flex flex-wrap items-center gap-2">
          {(presets.length > 0
            ? presets
            : [
                { id: 'wai-anima', display_name: 'WAI-ANIMA v1.0', supported_modes: ['txt2img', 'img2img'] },
                { id: 'anima-turbo', display_name: 'Anima Turbo v1.2b', supported_modes: ['txt2img', 'img2img'] },
                { id: 'wai-illustrious', display_name: 'WAI-Illustrious v17', supported_modes: ['txt2img', 'img2img'] },
                { id: 'qwen-image-2.1', display_name: 'Qwen-Image 2.1', supported_modes: ['txt2img', 'img2img', 'edit'] },
              ]
          ).map((p) => {
            const selected = p.id === presetId;
            return (
              <button
                key={p.id}
                type="button"
                onClick={() => setPresetId(p.id)}
                className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer ${
                  selected
                    ? 'border-brand bg-brand-soft text-brand shadow-xs'
                    : 'border-hairline bg-canvas text-secondary hover:border-brand/40 hover:text-ink'
                }`}
              >
                <Lightning className="h-3.5 w-3.5" weight={selected ? 'fill' : 'regular'} />
                <span>{p.display_name}</span>
                {p.supported_modes.includes('edit') && (
                  <span className="rounded bg-brand/15 px-1 py-0.5 text-[10px] font-semibold">
                    {isZh ? '修图' : 'Edit'}
                  </span>
                )}
              </button>
            );
          })}
        </div>

        {selectedPreset && (
          <p className="text-xs text-muted">
            {selectedPreset.description} ·{' '}
            <span className="font-mono">
              {selectedPreset.default_steps} steps · CFG {selectedPreset.default_cfg} ·{' '}
              {selectedPreset.weights_gib} GiB
            </span>
          </p>
        )}

        {/* Reference Image Bar (img2img / Qwen Instruction Edit) */}
        {refFile && refPreviewUrl && (
          <div className="flex flex-wrap items-center gap-3 rounded-xl border border-brand-border/50 bg-brand-soft/30 p-2.5">
            <img
              src={refPreviewUrl}
              alt="Reference"
              className="h-14 w-14 rounded-lg object-cover border border-hairline"
            />
            <div className="flex-1 min-w-0 space-y-1">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-medium text-ink truncate">{refFile.name}</span>
                {supportsInstructionEdit ? (
                  <div className="inline-flex rounded-lg border border-hairline bg-surface p-0.5 text-[11px]">
                    <button
                      type="button"
                      onClick={() => setEditMode('edit')}
                      className={`rounded-md px-2 py-0.5 cursor-pointer ${
                        editMode === 'edit' ? 'bg-brand text-white' : 'text-secondary'
                      }`}
                    >
                      {isZh ? '指令换装修图 (Edit)' : 'Instruction Edit'}
                    </button>
                    <button
                      type="button"
                      onClick={() => setEditMode('img2img')}
                      className={`rounded-md px-2 py-0.5 cursor-pointer ${
                        editMode === 'img2img' ? 'bg-brand text-white' : 'text-secondary'
                      }`}
                    >
                      {isZh ? '经典重绘 (img2img)' : 'Classic img2img'}
                    </button>
                  </div>
                ) : (
                  <Badge tone="neutral" mono={false}>
                    {isZh ? '图生图重绘 (img2img)' : 'img2img'}
                  </Badge>
                )}
              </div>
              {(!supportsInstructionEdit || editMode === 'img2img') && (
                <label className="flex items-center gap-2 text-xs text-secondary">
                  <span>{isZh ? `重绘幅度 Denoise: ${denoise.toFixed(2)}` : `Denoise: ${denoise.toFixed(2)}`}</span>
                  <input
                    type="range"
                    min={0.1}
                    max={1.0}
                    step={0.05}
                    value={denoise}
                    onChange={(e) => setDenoise(Number(e.target.value))}
                    className="w-36 accent-brand"
                  />
                </label>
              )}
            </div>
            <button
              type="button"
              onClick={() => setRefFile(null)}
              className="rounded-lg p-1 text-muted hover:bg-surface hover:text-danger cursor-pointer"
              aria-label="Remove reference image"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        )}

        {/* Main Prompt Input */}
        <div className="space-y-2.5">
          <textarea
            rows={3}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            onKeyDown={(e) => {
              if ((e.metaKey || e.ctrlKey) && e.key === 'Enter' && !generating) {
                e.preventDefault();
                void handleGenerate();
              }
            }}
            placeholder={
              refFile && supportsInstructionEdit && editMode === 'edit'
                ? isZh
                  ? '输入修图指令，例如：把校服换成黑色机能风皮夹克，背景改成霓虹雨夜街头…（Ctrl+Enter 出图）'
                  : 'Describe how to edit the reference image... (Ctrl+Enter)'
                : isZh
                  ? '直接输入画面描述或 Danbooru 标签，例如：masterpiece, 1girl, kita ikuyo, sunset street, vibrant anime illustration…（Ctrl+Enter 出图）'
                  : 'Enter prompt or Danbooru tags... (Ctrl+Enter to generate)'
            }
            className="w-full rounded-xl border border-hairline bg-canvas px-3.5 py-2.5 text-sm text-ink placeholder:text-muted focus:border-brand focus:outline-none resize-y"
          />

          <div className="flex flex-wrap items-center justify-between gap-2.5">
            <div className="flex flex-wrap items-center gap-2">
              <input
                ref={fileInputRef}
                type="file"
                accept="image/png,image/jpeg,image/webp"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0] ?? null;
                  if (f) {
                    setRefFile(f);
                    if (supportsInstructionEdit) setEditMode('edit');
                  }
                  e.target.value = '';
                }}
              />
              <Button
                variant="secondary"
                size="sm"
                onClick={() => fileInputRef.current?.click()}
              >
                <UploadSimple className="h-3.5 w-3.5" />
                {isZh ? '上传参考图' : 'Reference'}
              </Button>

              <select
                aria-label="Aspect Ratio"
                value={size}
                onChange={(e) => setSize(e.target.value)}
                className="h-8 rounded-lg border border-hairline bg-canvas px-2 text-xs text-ink focus:border-brand focus:outline-none"
              >
                {ASPECT_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {isZh ? opt.zh : opt.en}
                  </option>
                ))}
              </select>

              <select
                aria-label="Batch Size"
                value={batchSize}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                className="h-8 rounded-lg border border-hairline bg-canvas px-2 font-mono text-xs text-ink focus:border-brand focus:outline-none"
              >
                {[1, 2, 3, 4].map((n) => (
                  <option key={n} value={n}>
                    {isZh ? `一次 ${n} 张` : `${n} img`}
                  </option>
                ))}
              </select>

              <button
                type="button"
                onClick={() => setAdvancedOpen((v) => !v)}
                className="inline-flex items-center gap-1 rounded-lg border border-hairline bg-canvas px-2.5 h-8 text-xs text-secondary hover:text-ink cursor-pointer"
              >
                <SlidersHorizontal className="h-3.5 w-3.5" />
                <span>{isZh ? '高级参数' : 'Advanced'}</span>
                <CaretDown
                  className={`h-3 w-3 transition-transform ${advancedOpen ? 'rotate-180' : ''}`}
                />
              </button>
            </div>

            <Button
              variant="primary"
              size="md"
              disabled={generating || !prompt.trim() || !activeEndpoint || activeEndpoint.state === 'hunting'}
              onClick={() => void handleGenerate()}
            >
              {generating ? (
                <CircleNotch className="h-4 w-4 animate-spin" />
              ) : (
                <PaperPlaneTilt className="h-4 w-4" weight="fill" />
              )}
              {generating
                ? isZh
                  ? '生图中…'
                  : 'Generating…'
                : refFile
                  ? isZh
                    ? '开始改图'
                    : 'Generate Edit'
                  : isZh
                    ? '立即抽卡'
                    : 'Generate'}
            </Button>
          </div>
        </div>

        {/* Collapsible Advanced Drawer */}
        {advancedOpen && (
          <div className="rounded-xl border border-hairline bg-canvas p-3 space-y-2.5">
            <label className="block space-y-1">
              <span className="text-xs font-medium text-secondary">
                {isZh ? '负向提示词 (Negative Prompt，留空使用模型默认)' : 'Negative Prompt (optional)'}
              </span>
              <input
                type="text"
                value={negativePrompt}
                onChange={(e) => setNegativePrompt(e.target.value)}
                placeholder={selectedPreset?.default_negative_prompt || 'worst quality, low quality...'}
                className="h-8 w-full rounded-lg border border-hairline bg-surface px-2.5 text-xs text-ink focus:border-brand focus:outline-none"
              />
            </label>
            <div className="grid grid-cols-3 gap-2.5">
              <label className="block space-y-1">
                <span className="text-xs font-medium text-secondary">Seed</span>
                <input
                  type="number"
                  value={seedInput}
                  onChange={(e) => setSeedInput(e.target.value)}
                  placeholder={isZh ? '随机' : 'Random'}
                  className="h-8 w-full rounded-lg border border-hairline bg-surface px-2.5 font-mono text-xs text-ink"
                />
              </label>
              <label className="block space-y-1">
                <span className="text-xs font-medium text-secondary">Steps</span>
                <input
                  type="number"
                  min={1}
                  max={80}
                  value={stepsInput}
                  onChange={(e) => setStepsInput(e.target.value)}
                  placeholder={String(selectedPreset?.default_steps ?? 25)}
                  className="h-8 w-full rounded-lg border border-hairline bg-surface px-2.5 font-mono text-xs text-ink"
                />
              </label>
              <label className="block space-y-1">
                <span className="text-xs font-medium text-secondary">CFG</span>
                <input
                  type="number"
                  min={0}
                  max={20}
                  step={0.5}
                  value={cfgInput}
                  onChange={(e) => setCfgInput(e.target.value)}
                  placeholder={String(selectedPreset?.default_cfg ?? 4.5)}
                  className="h-8 w-full rounded-lg border border-hairline bg-surface px-2.5 font-mono text-xs text-ink"
                />
              </label>
            </div>
          </div>
        )}
      </Card>

      {/* Persistent Gallery */}
      <div className="space-y-3">
        {pendingRefHint && !refFile && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-warn/40 bg-warn/10 px-3.5 py-2.5 text-xs text-ink">
            <span>
              {isZh
                ? `已复刻 ${pendingRefHint.mode} 参数，请点击上方「上传参考图」补传底图${pendingRefHint.shaPrefix ? `（原图 SHA256: ${pendingRefHint.shaPrefix}…）` : ''}。`
                : `Reused ${pendingRefHint.mode} settings — attach the reference image above${pendingRefHint.shaPrefix ? ` (original SHA256: ${pendingRefHint.shaPrefix}…)` : ''}.`}
            </span>
            <button
              type="button"
              onClick={() => setPendingRefHint(null)}
              className="rounded-md px-2 py-1 text-[11px] font-medium text-secondary hover:bg-subtle hover:text-ink cursor-pointer"
            >
              {isZh ? '改回文生图' : 'Switch to txt2img'}
            </button>
          </div>
        )}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-ink flex items-center gap-2">
            <ImageIcon className="h-4 w-4 text-brand" />
            {isZh ? '永久画廊（关机停费后依然可浏览复刻）' : 'Persistent Gallery'}
            <Badge tone="neutral">{generations.length}</Badge>
          </h2>
          {(galleryPage > 0 || hasMoreGallery) && (
            <div className="flex items-center gap-2 text-xs">
              <Button
                variant="secondary"
                size="sm"
                disabled={galleryPage === 0 || galleryQ.isFetching}
                onClick={() => setGalleryPage((p) => Math.max(0, p - 1))}
              >
                {isZh ? '上一页' : 'Previous'}
              </Button>
              <span className="font-mono text-muted">
                {isZh ? `第 ${galleryPage + 1} 页` : `Page ${galleryPage + 1}`}
              </span>
              <Button
                variant="secondary"
                size="sm"
                disabled={!hasMoreGallery || galleryQ.isFetching}
                onClick={() => setGalleryPage((p) => p + 1)}
              >
                {isZh ? '下一页' : 'Next'}
              </Button>
            </div>
          )}
        </div>

        {galleryQ.isError ? (
          <Card className="p-6 border-danger/40">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="text-xs text-danger">
                {isZh
                  ? `加载永久画廊失败：${galleryQ.error instanceof Error ? galleryQ.error.message : String(galleryQ.error)}`
                  : `Failed to load gallery: ${galleryQ.error instanceof Error ? galleryQ.error.message : String(galleryQ.error)}`}
              </div>
              <Button variant="secondary" size="sm" onClick={() => void galleryQ.refetch()}>
                {isZh ? '重试' : 'Retry'}
              </Button>
            </div>
          </Card>
        ) : generations.length === 0 ? (
          <Card className="p-8">
            <EmptyState
              title={isZh ? '还没有生成过图片' : 'No generated images yet'}
              description={
                isZh
                  ? '选好上方模型、输入提示词点「立即抽卡」，生成的原图与 Seed 参数会自动永久存档在这里。'
                  : 'Pick a preset above, type a prompt, and generate. Outputs and seeds are archived here permanently.'
              }
            />
          </Card>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
            {generations.flatMap((gen) =>
              gen.images.map((asset) => (
                <Card
                  key={`${gen.id}-${asset.index}`}
                  className="overflow-hidden group border-hairline hover:border-brand/50 transition-colors"
                >
                  <button
                    type="button"
                    onClick={() => setLightbox({ gen, asset })}
                    className="block w-full aspect-[4/5] overflow-hidden bg-subtle cursor-pointer"
                  >
                    <AuthStudioImage
                      client={client}
                      url={asset.url}
                      alt={gen.prompt}
                      className="h-full w-full object-cover transition-transform duration-300 group-hover:scale-[1.02]"
                    />
                  </button>
                  <div className="p-3 space-y-2">
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <Badge tone="brand">{gen.preset_id}</Badge>
                        {gen.mode !== 'txt2img' && <Badge tone="neutral">{gen.mode}</Badge>}
                      </div>
                      <span className="font-mono text-[11px] text-muted">
                        #{asset.seed}
                      </span>
                    </div>
                    <p className="text-xs text-secondary line-clamp-2">{gen.prompt}</p>
                    <div className="flex items-center justify-between pt-1 border-t border-hairline/70">
                      <div className="flex items-center gap-1">
                        <button
                          type="button"
                          onClick={() => handleReuseSettings(gen, asset)}
                          className="rounded-md px-1.5 py-1 text-[11px] text-secondary hover:bg-subtle hover:text-ink cursor-pointer inline-flex items-center gap-1"
                        >
                          <ArrowCounterClockwise className="h-3 w-3" />
                          {isZh ? '复刻' : 'Reuse'}
                        </button>
                        <button
                          type="button"
                          onClick={() => void handleUseAsReference(gen, asset)}
                          className="rounded-md px-1.5 py-1 text-[11px] text-secondary hover:bg-subtle hover:text-ink cursor-pointer inline-flex items-center gap-1"
                        >
                          <UploadSimple className="h-3 w-3" />
                          {isZh ? '做底图' : 'Ref'}
                        </button>
                      </div>
                      <div className="flex items-center gap-1">
                        <button
                          type="button"
                          onClick={() => void handleDownloadAsset(gen, asset)}
                          className="rounded-md p-1 text-muted hover:bg-subtle hover:text-ink cursor-pointer"
                          title={isZh ? '下载原图' : 'Download'}
                          aria-label={isZh ? '下载原图' : 'Download image'}
                        >
                          <DownloadSimple className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={() => setPendingDeleteGen(gen)}
                          className="rounded-md px-1.5 py-1 text-[11px] text-muted hover:bg-subtle hover:text-danger cursor-pointer inline-flex items-center gap-1"
                          title={
                            gen.images.length > 1
                              ? isZh
                                ? `删除整批 (${gen.images.length} 张)`
                                : `Delete batch (${gen.images.length})`
                              : isZh
                                ? '删除'
                                : 'Delete'
                          }
                          aria-label={
                            gen.images.length > 1
                              ? isZh
                                ? `删除整批 ${gen.images.length} 张图片`
                                : `Delete entire batch of ${gen.images.length} images`
                              : isZh
                                ? '删除此图片'
                                : 'Delete image'
                          }
                        >
                          <Trash className="h-3.5 w-3.5" />
                          {gen.images.length > 1 && (
                            <span>{isZh ? `整批(${gen.images.length})` : `Batch(${gen.images.length})`}</span>
                          )}
                        </button>
                      </div>
                    </div>
                  </div>
                </Card>
              ))
            )}
          </div>
        )}
      </div>

      {/* Lightbox Modal */}
      {lightbox && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-xs"
          onClick={() => setLightbox(null)}
        >
          <div
            ref={lightboxRef}
            role="dialog"
            aria-modal="true"
            aria-label={isZh ? '图片详情预览' : 'Image inspection dialog'}
            className="max-w-4xl w-full max-h-[90vh] overflow-auto rounded-2xl border border-hairline bg-surface p-4 sm:p-5 grid grid-cols-1 md:grid-cols-2 gap-4"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="rounded-xl overflow-hidden bg-canvas flex items-center justify-center">
              <AuthStudioImage
                client={client}
                url={lightbox.asset.url}
                alt={lightbox.gen.prompt}
                eager
                className="max-h-[75vh] w-auto object-contain"
              />
            </div>
            <div className="flex flex-col justify-between space-y-4">
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <Badge tone="brand">{lightbox.gen.preset_id}</Badge>
                    <Badge tone="neutral">{lightbox.gen.mode}</Badge>
                    {lightbox.gen.active_accelerator && (
                      <Badge tone="ok">{lightbox.gen.active_accelerator}</Badge>
                    )}
                  </div>
                  <button
                    type="button"
                    onClick={() => setLightbox(null)}
                    aria-label={isZh ? '关闭预览' : 'Close preview'}
                    className="rounded-lg p-1 text-muted hover:bg-subtle hover:text-ink cursor-pointer"
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>
                <div className="space-y-1">
                  <div className="text-[11px] font-medium text-muted">Prompt</div>
                  <p className="rounded-xl border border-hairline bg-canvas p-2.5 text-xs text-ink whitespace-pre-wrap">
                    {lightbox.gen.prompt}
                  </p>
                </div>
                {lightbox.gen.negative_prompt && (
                  <div className="space-y-1">
                    <div className="text-[11px] font-medium text-muted">Negative Prompt</div>
                    <p className="rounded-xl border border-hairline bg-canvas p-2.5 text-xs text-secondary">
                      {lightbox.gen.negative_prompt}
                    </p>
                  </div>
                )}
                <div className="grid grid-cols-2 gap-2 font-mono text-xs text-secondary">
                  <div>Seed: {lightbox.asset.seed}</div>
                  <div>
                    Size: {lightbox.asset.width}×{lightbox.asset.height}
                  </div>
                  <div>Steps: {lightbox.gen.steps}</div>
                  <div>CFG: {lightbox.gen.cfg}</div>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2 pt-3 border-t border-hairline">
                <Button
                  variant="primary"
                  size="sm"
                  onClick={() => handleReuseSettings(lightbox.gen, lightbox.asset)}
                >
                  <ArrowCounterClockwise className="h-3.5 w-3.5" />
                  {isZh ? '复刻参数' : 'Reuse Settings'}
                </Button>
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => void handleUseAsReference(lightbox.gen, lightbox.asset)}
                >
                  <UploadSimple className="h-3.5 w-3.5" />
                  {isZh ? '设为底图' : 'Use as Reference'}
                </Button>
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => void handleDownloadAsset(lightbox.gen, lightbox.asset)}
                >
                  <DownloadSimple className="h-3.5 w-3.5" />
                  {isZh ? '下载' : 'Download'}
                </Button>
                <Button
                  variant="danger"
                  size="sm"
                  onClick={() => setPendingDeleteGen(lightbox.gen)}
                >
                  <Trash className="h-3.5 w-3.5" />
                  {lightbox.gen.images.length > 1
                    ? isZh
                      ? `删除整批 (${lightbox.gen.images.length} 张)`
                      : `Delete Batch (${lightbox.gen.images.length})`
                    : isZh
                      ? '删除'
                      : 'Delete'}
                </Button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Batch-Aware Delete Confirmation Dialog */}
      {pendingDeleteGen && (
        <div
          className="fixed inset-0 z-[60] flex items-center justify-center bg-black/75 p-4 backdrop-blur-xs"
          onClick={() => !deletingGen && setPendingDeleteGen(null)}
        >
          <div
            ref={deleteDialogRef}
            role="dialog"
            aria-modal="true"
            aria-label={isZh ? '确认删除生成记录' : 'Confirm gallery deletion'}
            className="max-w-md w-full rounded-2xl border border-hairline bg-surface p-5 space-y-4"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-ink">
                {pendingDeleteGen.images.length > 1
                  ? isZh
                    ? `确认删除整批 ${pendingDeleteGen.images.length} 张图片？`
                    : `Delete entire batch of ${pendingDeleteGen.images.length} images?`
                  : isZh
                    ? '确认删除这张图片？'
                    : 'Delete this image?'}
              </h3>
              <button
                type="button"
                disabled={deletingGen}
                onClick={() => setPendingDeleteGen(null)}
                aria-label={isZh ? '关闭对话框' : 'Close dialog'}
                className="rounded-lg p-1 text-muted hover:bg-subtle hover:text-ink cursor-pointer"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <p className="text-xs text-secondary leading-relaxed">
              {pendingDeleteGen.images.length > 1
                ? isZh
                  ? `该次生成包含 ${pendingDeleteGen.images.length} 张同批图片。删除后会一并永久移除该批次全部 ${pendingDeleteGen.images.length} 张原图及对象存储文件，且无法撤销。`
                  : `This generation contains ${pendingDeleteGen.images.length} images. Confirming will permanently remove all ${pendingDeleteGen.images.length} images from the gallery and object store.`
                : isZh
                  ? '删除后将永久移除画廊记录与对象存储中的原图文件，无法撤销。'
                  : 'This permanently removes the gallery entry and stored PNG from object storage.'}
            </p>
            <div className="flex items-center justify-end gap-2 pt-2 border-t border-hairline">
              <Button
                variant="secondary"
                size="sm"
                disabled={deletingGen}
                onClick={() => setPendingDeleteGen(null)}
              >
                {isZh ? '取消' : 'Cancel'}
              </Button>
              <Button
                variant="danger"
                size="sm"
                disabled={deletingGen}
                onClick={() => void handleConfirmDeleteGeneration()}
              >
                {deletingGen ? <CircleNotch className="h-3.5 w-3.5 animate-spin" /> : <Trash className="h-3.5 w-3.5" />}
                {pendingDeleteGen.images.length > 1
                  ? isZh
                    ? `确认删除全部 ${pendingDeleteGen.images.length} 张`
                    : `Delete All ${pendingDeleteGen.images.length}`
                  : isZh
                    ? '确认删除'
                    : 'Delete'}
              </Button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

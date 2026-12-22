import {
  ArrowCounterClockwise,
  ArrowsInSimple,
  ArrowsOutSimple,
  CircleNotch,
  Columns,
  DiceFive,
  DownloadSimple,
  Image as ImageIcon,
  Keyboard,
  PaperPlaneTilt,
  PlugsConnected,
  Plus,
  SlidersHorizontal,
  Sparkle,
  Trash,
  UploadSimple,
  WarningCircle,
  X,
} from '@phosphor-icons/react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import {
  type CSSProperties,
  type DragEvent,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import {
  type AccountRecord,
  type ApiClient,
  type CustomMediaLoraRecord,
  type ImageGenerationAssetRecord,
  type ImageGenerationRecord,
  type ImagePresetInfo,
  type MediaFamily,
  type MediaGenerationTaskRecord,
  type MediaLoraAttachment,
  type ModelEndpointRecord,
  type ProviderInfo,
} from '../lib/api';
import { formatEndpointState, type Locale } from '../lib/i18n';
import { useFocusTrap } from '../lib/useFocusTrap';
import { StudioComputeDrawer } from './StudioComputeDrawer';
import { StudioExternalApiModal } from './StudioExternalApiModal';
import { Badge, Button, EmptyState } from './ui/primitives';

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

interface GalleryItemRef {
  gen: ImageGenerationRecord;
  asset: ImageGenerationAssetRecord;
  key: string;
}

type DockPopover = 'model' | 'params' | 'count' | 'ratio' | 'lora' | 'seed' | 'refs' | 'help' | null;
type GalleryFilter = 'all' | 'h3' | 'edit' | 'classic';

const PAGE_SIZE = 24;
const MAX_SAFE_SEED_BIGINT = BigInt(Number.MAX_SAFE_INTEGER);
const EMPTY_PRESETS: ImagePresetInfo[] = [];
const EMPTY_LORAS: CustomMediaLoraRecord[] = [];
const EMPTY_TASKS: MediaGenerationTaskRecord[] = [];
const EMPTY_GENS: ImageGenerationRecord[] = [];
const MAX_CONCURRENT_IMAGE_FETCHES = 4;

const MEDIA_FAMILY_OPTIONS: ReadonlyArray<{ id: MediaFamily; label: string }> = [
  { id: 'minimax_h3_image', label: 'MiniMax H3-Image (DiT)' },
  { id: 'moss_image', label: 'MOSS-Image (DiT)' },
  { id: 'anima', label: 'Anima (Cosmos DiT)' },
  { id: 'sdxl', label: 'SDXL (Checkpoint)' },
  { id: 'qwen_image', label: 'Qwen-Image (DiT)' },
];

const DEFAULT_SIZE_CHOICES = [
  '1536x1536',
  '1344x1792',
  '1792x1344',
  '2048x1152',
  '1152x2048',
  '2048x2048',
  '1024x1024',
  '896x1152',
  '1152x896',
];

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
      { rootMargin: '220px' }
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
  return <img src={blobUrl} alt={alt} className={className} loading="lazy" draggable={false} />;
}

function isActiveTask(task: MediaGenerationTaskRecord): boolean {
  return ['queued', 'downloading', 'running', 'uploading'].includes(task.status);
}

function formatTaskStage(status: MediaGenerationTaskRecord['status'], isZh: boolean): string {
  if (status === 'queued') return isZh ? '排队中' : 'Queued';
  if (status === 'downloading') return isZh ? '下载权重' : 'Downloading';
  if (status === 'running') return isZh ? '显影采样' : 'Developing';
  if (status === 'uploading') return isZh ? '定影归档' : 'Archiving';
  if (status === 'succeeded') return isZh ? '已完成' : 'Done';
  if (status === 'cancelled') return isZh ? '已取消' : 'Cancelled';
  return isZh ? '失败' : 'Failed';
}

function parseRatioDims(sizeStr: string): { w: number; h: number; label: string } {
  const parts = sizeStr.toLowerCase().split('x');
  const w = Number(parts[0]) || 1024;
  const h = Number(parts[1]) || 1024;
  const gcd = (a: number, b: number): number => (b === 0 ? a : gcd(b, a % b));
  const g = gcd(w, h);
  const rw = Math.round(w / g);
  const rh = Math.round(h / g);
  const label = rw <= 21 && rh <= 21 ? `${rw}:${rh}` : `${w}×${h}`;
  return { w, h, label };
}

function renderHighlightedPrompt(
  text: string,
  refCount: number,
  supportsRef: boolean
): Array<{ text: string; kind: 'plain' | 'ok' | 'bad' }> {
  const out: Array<{ text: string; kind: 'plain' | 'ok' | 'bad' }> = [];
  const regex = /<Picture ([1-4])>/g;
  let last = 0;
  let match: RegExpExecArray | null = regex.exec(text);
  while (match !== null) {
    if (match.index > last) {
      out.push({ text: text.slice(last, match.index), kind: 'plain' });
    }
    const idx = Number(match[1]);
    const valid = supportsRef && idx <= refCount;
    out.push({ text: match[0], kind: valid ? 'ok' : 'bad' });
    last = match.index + match[0].length;
    match = regex.exec(text);
  }
  if (last < text.length) {
    out.push({ text: text.slice(last), kind: 'plain' });
  }
  return out;
}

export function ImageStudioView({
  client,
  locale,
  canManageEndpoints,
  accounts,
  providers,
  onNotify,
  onRefresh,
}: ImageStudioViewProps) {
  const queryClient = useQueryClient();
  const isZh = locale === 'zh';

  // --- Decoupled Media Studio Runtime Query ---
  const runtimeQ = useQuery({
    queryKey: ['media-studio-runtime'],
    queryFn: () => client.getMediaStudioRuntime(),
    refetchInterval: (query) => {
      const data = query.state.data;
      const st = data?.state;
      const pw = data?.prewarm_status?.status;
      if (st && ['hunting', 'warming', 'draining', 'stopping'].includes(st)) return 3000;
      if (st === 'warm' && (pw === 'downloading' || pw === 'loading')) return 4000;
      return 15000;
    },
    refetchIntervalInBackground: false,
  });
  const runtime = runtimeQ.data ?? null;
  const lastRuntimeStateRef = useRef<string | null>(null);
  useEffect(() => {
    if (!runtime) return;
    if (lastRuntimeStateRef.current !== null && lastRuntimeStateRef.current !== runtime.state) {
      void onRefresh();
    }
    lastRuntimeStateRef.current = runtime.state;
  }, [runtime, onRefresh]);

  const effectiveAcceleratorHint =
    runtime?.state === 'warm'
      ? runtime.active_accelerator || runtime.accelerator
      : runtime?.accelerator_fallback?.[0]?.accelerator || runtime?.accelerator || undefined;

  // --- Unified Models & LoRAs Queries ---
  const presetsQ = useQuery({
    queryKey: ['media-studio-models', effectiveAcceleratorHint ?? 'any'],
    queryFn: () => client.listMediaStudioModels(effectiveAcceleratorHint),
    placeholderData: (prev) => prev,
    staleTime: 30_000,
  });
  const presets = presetsQ.data ?? EMPTY_PRESETS;

  const lorasQ = useQuery({
    queryKey: ['media-studio-loras'],
    queryFn: () => client.listCustomMediaLoras(),
    staleTime: 30_000,
  });
  const allLoras = lorasQ.data ?? EMPTY_LORAS;

  // --- Async Generation Tasks (Active + Recent) ---
  const submittedPendingIdsRef = useRef<Set<string>>(new Set());
  const activeTasksQ = useQuery({
    queryKey: ['media-studio-active-tasks'],
    queryFn: () => client.listMediaStudioTasks({ active_only: true, limit: 50 }),
    refetchInterval: (query) => {
      const items = query.state.data ?? EMPTY_TASKS;
      return items.length > 0 || submittedPendingIdsRef.current.size > 0 ? 2000 : false;
    },
    refetchIntervalInBackground: false,
  });
  const activeTasks = activeTasksQ.data ?? EMPTY_TASKS;

  const tasksQ = useQuery({
    queryKey: ['media-studio-tasks'],
    queryFn: () => client.listMediaStudioTasks({ limit: 12 }),
    refetchInterval: (query) => {
      const items = query.state.data ?? EMPTY_TASKS;
      return items.some(isActiveTask) ||
        activeTasks.length > 0 ||
        submittedPendingIdsRef.current.size > 0
        ? 2000
        : false;
    },
    refetchIntervalInBackground: false,
  });
  const recentTasks = tasksQ.data ?? EMPTY_TASKS;
  const recentFailedTasks = useMemo(
    () =>
      recentTasks
        .filter((t) => t.status === 'failed' && Date.now() - t.updated_at < 120_000)
        .slice(0, 2),
    [recentTasks]
  );

  // Detect task completion -> refresh global gallery automatically
  const prevTaskStatesRef = useRef<Record<string, string>>({});
  useEffect(() => {
    let anyJustFinished = false;
    const mergedById = new Map<string, MediaGenerationTaskRecord>();
    for (const t of recentTasks) mergedById.set(t.id, t);
    for (const t of activeTasks) mergedById.set(t.id, t);

    const nextMap: Record<string, string> = {};
    for (const t of mergedById.values()) {
      nextMap[t.id] = t.status;
      if (!isActiveTask(t)) {
        submittedPendingIdsRef.current.delete(t.id);
      }
      const prev = prevTaskStatesRef.current[t.id];
      if (prev && ['queued', 'downloading', 'running', 'uploading'].includes(prev)) {
        if (t.status === 'succeeded') {
          anyJustFinished = true;
        } else if (t.status === 'failed') {
          onNotify(
            'danger',
            isZh
              ? `显影失败 (${t.preset_id})：${t.error_message || t.error_code || '未知错误'}`
              : `Generation failed (${t.preset_id}): ${t.error_message || t.error_code || 'Unknown error'}`
          );
        }
      }
    }
    for (const pendingId of submittedPendingIdsRef.current) {
      if (!(pendingId in nextMap) && prevTaskStatesRef.current[pendingId]) {
        nextMap[pendingId] = prevTaskStatesRef.current[pendingId];
      }
    }
    prevTaskStatesRef.current = nextMap;
    if (anyJustFinished) {
      void Promise.all([
        queryClient.invalidateQueries({ queryKey: ['image-studio-generations'] }),
        queryClient.invalidateQueries({ queryKey: ['media-studio-runtime'] }),
        onRefresh(),
      ]);
      onNotify('ok', isZh ? '冲洗完成，已归档至永久看片台' : 'Developed and archived to gallery.');
    }
  }, [recentTasks, activeTasks, queryClient, onRefresh, onNotify, isZh]);

  // --- Global Persistent Gallery (NEVER partitioned by endpoint_id!) ---
  const [galleryPage, setGalleryPage] = useState(0);
  const [galleryFilter, setGalleryFilter] = useState<GalleryFilter>('all');
  const [rowHeight, setRowHeight] = useState(232);

  const galleryQ = useQuery({
    queryKey: ['image-studio-generations', 'global', galleryPage],
    queryFn: () =>
      client.listImageStudioGenerations({
        limit: PAGE_SIZE + 1,
        offset: galleryPage * PAGE_SIZE,
      }),
  });
  const rawGenerations = galleryQ.data ?? EMPTY_GENS;
  const hasMoreGallery = rawGenerations.length > PAGE_SIZE;
  const generations = hasMoreGallery ? rawGenerations.slice(0, PAGE_SIZE) : rawGenerations;

  const flatPrints = useMemo<GalleryItemRef[]>(() => {
    const out: GalleryItemRef[] = [];
    for (const gen of generations) {
      if (galleryFilter === 'h3' && gen.preset_id !== 'minimax-h3-image') continue;
      if (galleryFilter === 'edit' && gen.mode === 'txt2img') continue;
      if (galleryFilter === 'classic' && gen.preset_id === 'minimax-h3-image') continue;
      for (const asset of gen.images) {
        out.push({ gen, asset, key: `${gen.id}-${asset.index}` });
      }
    }
    return out;
  }, [generations, galleryFilter]);

  // --- Recipe Composer State ---
  const [presetId, setPresetId] = useState('minimax-h3-image');
  const [prompt, setPrompt] = useState('');
  const [negativePrompt, setNegativePrompt] = useState('');
  const [size, setSize] = useState('3104x3104');
  const [expandPrompt, setExpandPrompt] = useState(true);
  const [batchSize, setBatchSize] = useState(1);
  const [seedInput, setSeedInput] = useState('');
  const [stepsInput, setStepsInput] = useState('');
  const [cfgInput, setCfgInput] = useState('');
  const [denoise, setDenoise] = useState(0.65);
  const [selectedLoras, setSelectedLoras] = useState<MediaLoraAttachment[]>([]);
  const [refFiles, setRefFiles] = useState<File[]>([]);
  const [refPreviewUrls, setRefPreviewUrls] = useState<string[]>([]);
  const [pendingRefHint, setPendingRefHint] = useState<{
    mode: 'img2img' | 'edit';
    shaPrefix: string | null;
    count: number;
  } | null>(null);
  const [editMode, setEditMode] = useState<'img2img' | 'edit'>('edit');
  const [submittingTask, setSubmittingTask] = useState(false);

  // --- Opus 5.5 Popovers, Drawers, Drag-Drop & Loupe State ---
  const [activePopover, setActivePopover] = useState<DockPopover>(null);
  const [computeDrawerOpen, setComputeDrawerOpen] = useState(false);
  const [externalApiModalOpen, setExternalApiModalOpen] = useState(false);
  const [promptExpanded, setPromptExpanded] = useState(false);
  const [draggingPrint, setDraggingPrint] = useState<GalleryItemRef | null>(null);
  const [dockDragOver, setDockDragOver] = useState(false);

  // Inline custom HF Model & LoRA creation inside popovers
  const [showRegModel, setShowRegModel] = useState(false);
  const [newModelId, setNewModelId] = useState('');
  const [newModelName, setNewModelName] = useState('');
  const [newModelFamily, setNewModelFamily] = useState<MediaFamily>('minimax_h3_image');
  const [newModelRepo, setNewModelRepo] = useState('');
  const [newModelFile, setNewModelFile] = useState('');
  const [newModelSizeGib, setNewModelSizeGib] = useState('19.5');

  const [showRegLora, setShowRegLora] = useState(false);
  const [confirmDeleteLoraId, setConfirmDeleteLoraId] = useState<string | null>(null);
  const [newLoraSource, setNewLoraSource] = useState<'upload' | 'url' | 'huggingface'>('upload');
  const [newLoraId, setNewLoraId] = useState('');
  const [newLoraName, setNewLoraName] = useState('');
  const [newLoraRepo, setNewLoraRepo] = useState('');
  const [newLoraFile, setNewLoraFile] = useState('');
  const [newLoraUrl, setNewLoraUrl] = useState('');
  const [newLoraUploadFile, setNewLoraUploadFile] = useState<File | null>(null);
  const [newLoraStrength, setNewLoraStrength] = useState('0.8');
  const [catalogBusy, setCatalogBusy] = useState(false);

  // Loupe Inspector & A/B Compare
  const [loupeItem, setLoupeItem] = useState<GalleryItemRef | null>(null);
  const [comparePendingA, setComparePendingA] = useState<GalleryItemRef | null>(null);
  const [compareB, setCompareB] = useState<GalleryItemRef | null>(null);
  const [splitPct, setSplitPct] = useState(50);
  const [pendingDeleteGen, setPendingDeleteGen] = useState<ImageGenerationRecord | null>(null);
  const [deletingGen, setDeletingGen] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const promptRef = useRef<HTMLTextAreaElement | null>(null);

  // Smooth auto-grow prompt textarea in compact mode (2 to ~8 lines)
  useEffect(() => {
    const ta = promptRef.current;
    if (!ta) return;
    if (promptExpanded) {
      ta.style.height = '';
      return;
    }
    ta.style.height = 'auto';
    const nextH = Math.min(200, Math.max(58, ta.scrollHeight));
    ta.style.height = `${nextH}px`;
  }, [prompt, promptExpanded]);
  const dockRef = useRef<HTMLDivElement | null>(null);
  const loupeRef = useRef<HTMLDivElement | null>(null);
  const deleteDialogRef = useRef<HTMLDivElement | null>(null);
  const splitFrameRef = useRef<HTMLDivElement | null>(null);

  useFocusTrap(loupeRef, Boolean(loupeItem) && !pendingDeleteGen);
  useFocusTrap(deleteDialogRef, Boolean(pendingDeleteGen));

  const selectedPreset = useMemo(
    () => presets.find((p) => p.id === presetId) ?? presets[0] ?? null,
    [presets, presetId]
  );

  useEffect(() => {
    if (presets.length > 0 && !presets.some((p) => p.id === presetId)) {
      setPresetId(presets[0].id);
    }
  }, [presets, presetId]);

  const maxRefImages = selectedPreset?.max_reference_images ?? 1;
  const supportsInstructionEdit = Boolean(selectedPreset?.supported_modes.includes('edit'));
  const supportsImg2Img = Boolean(selectedPreset?.supported_modes.includes('img2img'));
  const supportsPromptExpand = selectedPreset?.family === 'minimax_h3_image';

  const matchingLoras = useMemo(
    () => (selectedPreset ? allLoras.filter((l) => l.family === selectedPreset.family) : EMPTY_LORAS),
    [allLoras, selectedPreset]
  );

  // Drop LoRAs from another family only after LoRA catalog has loaded
  useEffect(() => {
    if (!selectedPreset || !lorasQ.isSuccess) return;
    const allowed = new Set(matchingLoras.map((l) => l.id));
    setSelectedLoras((prev) => {
      const filtered = prev.filter((item) => allowed.has(item.lora_id));
      return filtered.length === prev.length ? prev : filtered;
    });
  }, [selectedPreset, lorasQ.isSuccess, matchingLoras]);

  useEffect(() => {
    if (supportsInstructionEdit && !supportsImg2Img) {
      setEditMode('edit');
    } else if (!supportsInstructionEdit && editMode === 'edit') {
      setEditMode('img2img');
    }
  }, [supportsInstructionEdit, supportsImg2Img, editMode]);

  useEffect(() => {
    if (!selectedPreset) return;
    setRefFiles((prev) => (prev.length > maxRefImages ? prev.slice(0, maxRefImages) : prev));
  }, [selectedPreset, maxRefImages]);

  useEffect(() => {
    const urls = refFiles.map((f) => URL.createObjectURL(f));
    setRefPreviewUrls(urls);
    if (refFiles.length > 0) setPendingRefHint(null);
    return () => {
      for (const u of urls) URL.revokeObjectURL(u);
    };
  }, [refFiles]);

  // Close popovers on outside click
  useEffect(() => {
    if (!activePopover) return;
    const onDown = (e: MouseEvent) => {
      if (dockRef.current && !dockRef.current.contains(e.target as Node)) {
        setActivePopover(null);
      }
    };
    document.addEventListener('mousedown', onDown);
    return () => document.removeEventListener('mousedown', onDown);
  }, [activePopover]);

  const handleReuseSettings = useCallback(
    (gen: ImageGenerationRecord, asset: ImageGenerationAssetRecord) => {
      setPresetId(gen.preset_id);
      setPrompt(gen.prompt);
      setNegativePrompt(gen.negative_prompt);
      setSize(`${gen.width}x${gen.height}`);
      setSeedInput(String(asset.seed));
      setStepsInput(String(gen.steps));
      setCfgInput(String(gen.cfg));
      setBatchSize(Math.max(1, Math.min(4, gen.batch_size || 1)));
      setDenoise(Math.max(0.1, Math.min(1.0, gen.denoise || 0.65)));
      if (gen.loras && gen.loras.length > 0) {
        setSelectedLoras(
          gen.loras.map((l) => {
            const parsed = Number(l.strength);
            return { lora_id: l.lora_id, strength: Number.isFinite(parsed) ? parsed : 0.8 };
          })
        );
      } else {
        setSelectedLoras([]);
      }
      setRefFiles([]);
      if (gen.mode === 'txt2img') {
        setPendingRefHint(null);
        onNotify('ok', isZh ? '已载入文生图配方与 LoRA' : 'Loaded recipe & LoRAs.');
      } else {
        setEditMode(gen.mode);
        setPendingRefHint({
          mode: gen.mode,
          shaPrefix: gen.reference_sha256 ? gen.reference_sha256.slice(0, 12) : null,
          count: gen.reference_sha256s?.length || 1,
        });
        onNotify(
          'ok',
          isZh
            ? `已载入 ${gen.mode} 配方，请拖入或上传原参考图后冲洗`
            : `Loaded ${gen.mode} recipe — attach reference image(s) before developing.`
        );
      }
      setLoupeItem(null);
      setCompareB(null);
      promptRef.current?.focus();
    },
    [isZh, onNotify]
  );

  // Global Darkroom keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const inInput =
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target instanceof HTMLSelectElement;

      if (e.key === 'Escape') {
        if (pendingDeleteGen) setPendingDeleteGen(null);
        else if (loupeItem) {
          setLoupeItem(null);
          setCompareB(null);
        } else if (activePopover) setActivePopover(null);
        else if (externalApiModalOpen) setExternalApiModalOpen(false);
        else if (computeDrawerOpen) setComputeDrawerOpen(false);
        else if (promptExpanded) setPromptExpanded(false);
        else if (comparePendingA) setComparePendingA(null);
        return;
      }

      if (loupeItem && !pendingDeleteGen) {
        const idx = flatPrints.findIndex((p) => p.key === loupeItem.key);
        if (e.key === 'ArrowLeft' && idx > 0) {
          e.preventDefault();
          setLoupeItem(flatPrints[idx - 1]);
          return;
        }
        if (e.key === 'ArrowRight' && idx >= 0 && idx < flatPrints.length - 1) {
          e.preventDefault();
          setLoupeItem(flatPrints[idx + 1]);
          return;
        }
        if (!inInput && e.key.toLowerCase() === 'r') {
          e.preventDefault();
          handleReuseSettings(loupeItem.gen, loupeItem.asset);
          return;
        }
        if (!inInput && e.key.toLowerCase() === 'c') {
          e.preventDefault();
          if (compareB) {
            setCompareB(null);
          } else {
            const other = flatPrints.find((p) => p.key !== loupeItem.key) ?? null;
            if (other) {
              setCompareB(other);
              setSplitPct(50);
            }
          }
          return;
        }
      }

      if (inInput || computeDrawerOpen || externalApiModalOpen || pendingDeleteGen) return;
      if (e.key === '/') {
        e.preventDefault();
        promptRef.current?.focus();
      } else if (e.key.toLowerCase() === 'e') {
        e.preventDefault();
        setComputeDrawerOpen(true);
      }
    };
    document.addEventListener('keydown', onKeyDown);
    return () => document.removeEventListener('keydown', onKeyDown);
  }, [
    pendingDeleteGen,
    loupeItem,
    activePopover,
    computeDrawerOpen,
    externalApiModalOpen,
    comparePendingA,
    compareB,
    flatPrints,
    handleReuseSettings,
  ]);

  const sizeOptions = useMemo(() => {
    const rec = selectedPreset?.recommended_sizes ?? [];
    const merged = Array.from(new Set([...rec, size, ...DEFAULT_SIZE_CHOICES])).slice(0, 9);
    return merged.map((s) => ({ id: s, ...parseRatioDims(s) }));
  }, [selectedPreset, size]);

  const insertTokenIntoPrompt = (token: string) => {
    const ta = promptRef.current;
    const start = ta?.selectionStart ?? prompt.length;
    const end = ta?.selectionEnd ?? prompt.length;
    const before = prompt.slice(0, start);
    const after = prompt.slice(end);
    const padL = before.length > 0 && !/\s$/.test(before) ? ' ' : '';
    const padR = after.length > 0 && !/^\s/.test(after) ? ' ' : ' ';
    const next = `${before}${padL}${token}${padR}${after}`;
    setPrompt(next);
    requestAnimationFrame(() => {
      if (ta) {
        const pos = (before + padL + token + padR).length;
        ta.focus();
        ta.setSelectionRange(pos, pos);
      }
    });
  };

  const handleSelectPreset = (p: ImagePresetInfo) => {
    setPresetId(p.id);
    const defaultSize = `${p.default_width}x${p.default_height}`;
    if (p.recommended_sizes.length > 0 && !p.recommended_sizes.includes(size)) {
      setSize(p.recommended_sizes[0] || defaultSize);
    }
    if (p.supported_modes.includes('edit') && !p.supported_modes.includes('img2img')) {
      setEditMode('edit');
    }
    setActivePopover(null);
  };

  const handlePromotePrintAsReference = async (
    gen: ImageGenerationRecord,
    asset: ImageGenerationAssetRecord
  ) => {
    try {
      const blob = await client.fetchImageStudioAssetBlob(asset.url);
      const mime = blob.type && blob.type.startsWith('image/') ? blob.type : 'image/png';
      const ext = mime === 'image/webp' ? 'webp' : mime === 'image/jpeg' ? 'jpg' : 'png';
      const file = new File([blob], `${gen.id}_${asset.index}.${ext}`, { type: mime });
      let slotNum = 1;
      setRefFiles((prev) => {
        if (maxRefImages <= 1) {
          slotNum = 1;
          return [file];
        }
        if (prev.length >= maxRefImages) {
          slotNum = maxRefImages;
          return [...prev.slice(1), file];
        }
        slotNum = prev.length + 1;
        return [...prev, file];
      });
      if (supportsInstructionEdit) setEditMode('edit');
      const tok = `<Picture ${slotNum}>`;
      if (supportsInstructionEdit && !prompt.includes(tok)) {
        setPrompt((prev) => (prev.trim() ? `${prev.trim()} ${tok} ` : `${tok} `));
      }
      setLoupeItem(null);
      setCompareB(null);
      setActivePopover(null);
      onNotify(
        'ok',
        isZh
          ? `已设为参考图 ${supportsInstructionEdit ? tok : ''}`
          : `Attached as reference ${supportsInstructionEdit ? tok : ''}`
      );
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    }
  };

  const handleDockDrop = async (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDockDragOver(false);
    const localFiles = Array.from(e.dataTransfer.files ?? []).filter((f) =>
      ['image/png', 'image/jpeg', 'image/webp'].includes(f.type)
    );
    if (localFiles.length > 0) {
      setRefFiles((prev) => {
        const combined = maxRefImages > 1 ? [...prev, ...localFiles] : [localFiles[0]];
        return combined.slice(0, maxRefImages);
      });
      if (supportsInstructionEdit) setEditMode('edit');
      onNotify('ok', isZh ? `已添加 ${localFiles.length} 张参考图` : `Added ${localFiles.length} ref(s).`);
      return;
    }
    if (draggingPrint) {
      const target = draggingPrint;
      setDraggingPrint(null);
      await handlePromotePrintAsReference(target.gen, target.asset);
    }
  };

  const handleQuickCompare = (item: GalleryItemRef) => {
    if (!comparePendingA) {
      setComparePendingA(item);
      onNotify(
        'ok',
        isZh
          ? '已标记为 A 图 — 再点击任意另一张作品的「对比」进入 A/B 分屏'
          : 'Marked as A — click Compare on a second print to inspect A/B.'
      );
      return;
    }
    if (comparePendingA.key === item.key) {
      setComparePendingA(null);
      return;
    }
    const a = comparePendingA;
    setComparePendingA(null);
    setLoupeItem(a);
    setCompareB(item);
    setSplitPct(50);
  };

  const toggleLora = (lora: CustomMediaLoraRecord) => {
    setSelectedLoras((prev) => {
      const exists = prev.some((x) => x.lora_id === lora.id);
      if (exists) return prev.filter((x) => x.lora_id !== lora.id);
      if (prev.length >= 4) {
        onNotify('danger', isZh ? '单次最多叠加 4 个 LoRA' : 'At most 4 LoRAs per generation.');
        return prev;
      }
      return [...prev, { lora_id: lora.id, strength: lora.default_strength }];
    });
  };

  const handleCreateCustomModel = async () => {
    setCatalogBusy(true);
    try {
      const created = await client.createCustomMediaModel({
        id: newModelId.trim().toLowerCase(),
        display_name: newModelName.trim(),
        family: newModelFamily,
        primary_repo_id: newModelRepo.trim(),
        primary_repo_file: newModelFile.trim(),
        size_gib: Number(newModelSizeGib) || 6.5,
      });
      await queryClient.invalidateQueries({ queryKey: ['media-studio-models'] });
      setPresetId(created.id);
      setNewModelId('');
      setNewModelName('');
      setNewModelRepo('');
      setNewModelFile('');
      setShowRegModel(false);
      onNotify(
        'ok',
        isZh ? `已注册自定义模型 ${created.display_name}（热卡动态生效）` : `Registered ${created.display_name}.`
      );
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setCatalogBusy(false);
    }
  };

  const handleDeleteCustomModel = async (id: string) => {
    setCatalogBusy(true);
    try {
      await client.deleteCustomMediaModel(id);
      await queryClient.invalidateQueries({ queryKey: ['media-studio-models'] });
      onNotify('ok', isZh ? `已删除自定义模型 ${id}` : `Deleted custom model ${id}.`);
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setCatalogBusy(false);
    }
  };

  const handlePickLoraFile = (file: File | null) => {
    setNewLoraUploadFile(file);
    if (!file) return;
    const stem = file.name.replace(/\.safetensors$/i, '');
    if (!newLoraName.trim()) {
      setNewLoraName(stem.slice(0, 64));
    }
    if (!newLoraId.trim()) {
      const slug = stem
        .toLowerCase()
        .replace(/[^a-z0-9_-]+/g, '-')
        .replace(/^[^a-z0-9]+|[-_]+$/g, '')
        .slice(0, 48);
      setNewLoraId(slug.length >= 2 ? slug : `lora-${Date.now().toString(36).slice(-5)}`);
    }
  };

  const handleCreateCustomLora = async () => {
    const trimmed = newLoraStrength.trim();
    const parsedStr = trimmed === '' ? 0.8 : Number(trimmed);
    if (!Number.isFinite(parsedStr) || parsedStr < -2 || parsedStr > 2) {
      onNotify('danger', isZh ? 'LoRA 强度必须在 -2.0 到 2.0 之间' : 'LoRA strength must be -2.0..2.0.');
      return;
    }
    const targetFamily = selectedPreset?.family ?? 'minimax_h3_image';
    setCatalogBusy(true);
    try {
      let created: CustomMediaLoraRecord;
      if (newLoraSource === 'upload') {
        if (!newLoraUploadFile) {
          onNotify('danger', isZh ? '请先选择 .safetensors 文件' : 'Please select a .safetensors file.');
          return;
        }
        const form = new FormData();
        form.append('id', newLoraId.trim().toLowerCase());
        form.append('display_name', newLoraName.trim());
        form.append('family', targetFamily);
        form.append('default_strength', String(parsedStr));
        form.append('file', newLoraUploadFile);
        created = await client.uploadCustomMediaLora(form);
      } else if (newLoraSource === 'url') {
        created = await client.createCustomMediaLora({
          id: newLoraId.trim().toLowerCase(),
          display_name: newLoraName.trim(),
          family: targetFamily,
          source_type: 'url',
          source_url: newLoraUrl.trim(),
          filename: newLoraFile.trim() || undefined,
          default_strength: parsedStr,
        });
      } else {
        created = await client.createCustomMediaLora({
          id: newLoraId.trim().toLowerCase(),
          display_name: newLoraName.trim(),
          family: targetFamily,
          source_type: 'huggingface',
          repo_id: newLoraRepo.trim(),
          repo_file: newLoraFile.trim(),
          default_strength: parsedStr,
        });
      }
      await queryClient.invalidateQueries({ queryKey: ['media-studio-loras'] });
      setSelectedLoras((prev) =>
        prev.length < 4 ? [...prev, { lora_id: created.id, strength: created.default_strength }] : prev
      );
      setNewLoraId('');
      setNewLoraName('');
      setNewLoraRepo('');
      setNewLoraFile('');
      setNewLoraUrl('');
      setNewLoraUploadFile(null);
      setShowRegLora(false);
      onNotify('ok', isZh ? `已添加并挂载 LoRA「${created.display_name}」` : `Added LoRA ${created.display_name}.`);
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setCatalogBusy(false);
    }
  };

  const handleDeleteCustomLora = async (id: string) => {
    setCatalogBusy(true);
    try {
      await client.deleteCustomMediaLora(id);
      await queryClient.invalidateQueries({ queryKey: ['media-studio-loras'] });
      setSelectedLoras((prev) => prev.filter((x) => x.lora_id !== id));
      setConfirmDeleteLoraId((cur) => (cur === id ? null : cur));
      onNotify('ok', isZh ? `已从服务器永久删除 LoRA ${id}` : `Deleted LoRA ${id} from server.`);
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setCatalogBusy(false);
    }
  };

  const isSelectedPresetIncompatible =
    runtime?.state === 'warm' && selectedPreset?.accelerator_fit === 'incompatible';
  const canSubmitGeneration = Boolean(
    !submittingTask &&
      prompt.trim() &&
      runtime?.configured &&
      runtime.state !== 'hunting' &&
      runtime.state !== 'error' &&
      runtime.state !== 'stopping' &&
      !isSelectedPresetIncompatible
  );

  const handleGenerate = async () => {
    if (!runtime?.configured) {
      setComputeDrawerOpen(true);
      onNotify('danger', isZh ? '请先在右侧「算力引擎」选择账号并保存配置' : 'Configure Compute Engine first.');
      return;
    }
    if (runtime.state === 'error' || runtime.state === 'stopping') {
      setComputeDrawerOpen(true);
      onNotify(
        'danger',
        isZh ? '算力引擎需要先确认停机并恢复后再发起冲洗' : 'Recover Compute Engine from error state first.'
      );
      return;
    }
    if (runtime.state === 'hunting' || isSelectedPresetIncompatible || submittingTask) return;
    const cleanPrompt = prompt.trim();
    if (!cleanPrompt) return;
    if (pendingRefHint && refFiles.length === 0) {
      onNotify(
        'danger',
        isZh
          ? `当前载入的是 ${pendingRefHint.mode} 配方，请先拖入或上传参考图，或清除提示改为文生图`
          : `Reused ${pendingRefHint.mode} recipe requires reference image(s) or clearing hint.`
      );
      return;
    }
    let parsedSeed: number | undefined;
    const rawSeed = seedInput.trim();
    if (rawSeed) {
      if (!/^\d+$/.test(rawSeed)) {
        onNotify('danger', isZh ? 'Seed 必须是非负整数' : 'Seed must be a non-negative integer.');
        return;
      }
      const bigSeed = BigInt(rawSeed);
      if (bigSeed > MAX_SAFE_SEED_BIGINT) {
        onNotify('danger', isZh ? 'Seed 超出安全整数上限' : 'Seed exceeds safe integer limit.');
        return;
      }
      parsedSeed = Number(bigSeed);
    }
    const parsedSteps = stepsInput.trim() ? Number(stepsInput.trim()) : undefined;
    const parsedCfg = cfgInput.trim() ? Number(cfgInput.trim()) : undefined;

    setSubmittingTask(true);
    setActivePopover(null);
    try {
      let createdTask: MediaGenerationTaskRecord;
      if (refFiles.length > 0) {
        const form = new FormData();
        for (const f of refFiles) form.append('images', f);
        form.append('prompt', cleanPrompt);
        form.append('model', presetId);
        const resolvedMode =
          supportsInstructionEdit && (!supportsImg2Img || editMode === 'edit') ? 'edit' : 'img2img';
        form.append('mode', resolvedMode);
        form.append('n', String(batchSize));
        form.append('size', size);
        form.append('denoise', resolvedMode === 'edit' ? '1' : String(denoise));
        if (selectedLoras.length > 0) form.append('loras', JSON.stringify(selectedLoras));
        if (supportsPromptExpand && expandPrompt) form.append('expand_prompt', 'true');
        if (negativePrompt.trim()) form.append('negative_prompt', negativePrompt.trim());
        if (parsedSeed !== undefined && Number.isFinite(parsedSeed)) form.append('seed', String(parsedSeed));
        if (parsedSteps !== undefined && Number.isFinite(parsedSteps)) form.append('steps', String(parsedSteps));
        if (parsedCfg !== undefined && Number.isFinite(parsedCfg)) form.append('cfg', String(parsedCfg));
        createdTask = await client.submitMediaStudioRuntimeTaskForm(form);
      } else {
        createdTask = await client.submitMediaStudioRuntimeTaskJson({
          model: presetId,
          prompt: cleanPrompt,
          negative_prompt: negativePrompt.trim() || undefined,
          n: batchSize,
          size,
          steps: parsedSteps !== undefined && Number.isFinite(parsedSteps) ? parsedSteps : undefined,
          cfg: parsedCfg !== undefined && Number.isFinite(parsedCfg) ? parsedCfg : undefined,
          seed: parsedSeed !== undefined && Number.isFinite(parsedSeed) ? parsedSeed : undefined,
          loras: selectedLoras.length > 0 ? selectedLoras : undefined,
          expand_prompt: supportsPromptExpand ? expandPrompt : false,
        });
      }
      prevTaskStatesRef.current[createdTask.id] = createdTask.status;
      if (isActiveTask(createdTask)) {
        submittedPendingIdsRef.current.add(createdTask.id);
      }
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ['media-studio-tasks'] }),
        queryClient.invalidateQueries({ queryKey: ['media-studio-active-tasks'] }),
        queryClient.invalidateQueries({ queryKey: ['media-studio-runtime'] }),
        ...(createdTask.status === 'succeeded'
          ? [queryClient.invalidateQueries({ queryKey: ['image-studio-generations'] })]
          : []),
      ]);
      onNotify(
        'ok',
        isZh ? '已加入暗房显影队列（可继续写下一条，刷新不丢任务）' : 'Queued for developing.'
      );
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setSubmittingTask(false);
    }
  };

  const handleCancelTask = async (taskId: string) => {
    try {
      await client.cancelMediaStudioTask(taskId);
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ['media-studio-tasks'] }),
        queryClient.invalidateQueries({ queryKey: ['media-studio-active-tasks'] }),
      ]);
      onNotify('ok', isZh ? '已发送停止显影指令' : 'Cancellation requested.');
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
      const ext = blob.type === 'image/webp' ? 'webp' : blob.type === 'image/jpeg' ? 'jpg' : 'png';
      a.download = `${gen.preset_id}_${gen.id}_${asset.seed}.${ext}`;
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
      if (loupeItem?.gen.id === target.id) {
        setLoupeItem(null);
        setCompareB(null);
      }
      if (compareB?.gen.id === target.id) setCompareB(null);
      if (comparePendingA?.gen.id === target.id) setComparePendingA(null);
      setPendingDeleteGen(null);
      await queryClient.invalidateQueries({ queryKey: ['image-studio-generations'] });
      onNotify(
        'ok',
        target.images.length > 1
          ? isZh
            ? `已删除整批 ${target.images.length} 张作品`
            : `Deleted batch of ${target.images.length} prints.`
          : isZh
            ? '已从看片台永久删除'
            : 'Deleted from gallery.'
      );
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setDeletingGen(false);
    }
  };

  const handleSplitPointerMove = (clientX: number) => {
    const rect = splitFrameRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return;
    const pct = Math.max(4, Math.min(96, ((clientX - rect.left) / rect.width) * 100));
    setSplitPct(pct);
  };

  const runtimeState = runtime?.state ?? 'sleeping';
  const isWarm = runtimeState === 'warm';
  const isHuntingOrWarming = runtimeState === 'hunting' || runtimeState === 'warming';
  const isStoppingState = runtimeState === 'stopping' || runtimeState === 'draining';
  const isErrorState = runtimeState === 'error';
  const backingAccount = useMemo(
    () => (runtime?.account_id ? accounts.find((a) => a.id === runtime.account_id) ?? null : null),
    [accounts, runtime?.account_id]
  );
  const isAccountFrozen = backingAccount?.status === 'frozen';
  const needsEngineRecovery = Boolean(runtime?.configured && (isErrorState || isAccountFrozen));
  const activeGpuLabel = runtime?.active_accelerator || runtime?.accelerator || 'GPU';
  const schedBadge =
    runtime?.schedule_config?.enabled && !isWarm && !isHuntingOrWarming && !needsEngineRecovery
      ? `${isZh ? '定时' : 'Sched'} ${runtime.schedule_config.time_hhmm} ${
          runtime.schedule_config.timezone === 'Asia/Tokyo' ? 'JST' : 'SGT'
        }`
      : null;

  const effectiveSteps = stepsInput.trim() || String(selectedPreset?.default_steps ?? 6);
  const currentRatioLabel = parseRatioDims(size).label;
  const promptTokens = useMemo(
    () => renderHighlightedPrompt(prompt, refFiles.length, supportsInstructionEdit),
    [prompt, refFiles.length, supportsInstructionEdit]
  );

  return (
    <div className="relative min-h-[calc(100vh-140px)]">
      {/* 2px Top-Edge GPU Thermal Line */}
      <div
        aria-hidden="true"
        className={`fixed top-0 left-0 right-0 h-[2px] z-[60] pointer-events-none overflow-hidden transition-colors ${
          needsEngineRecovery
            ? 'bg-danger'
            : isWarm
              ? activeTasks.length > 0
                ? 'bg-ok studio-thermal-breathe-fast'
                : 'bg-ok studio-thermal-breathe'
              : isHuntingOrWarming || isStoppingState
                ? 'bg-hairline studio-thermal-scan'
                : 'bg-transparent'
        }`}
      />

      {/* Minimal Darkroom / Light-Table Top Strip */}
      <div className="flex flex-wrap items-center justify-between gap-3 pb-3 mb-4 border-b border-hairline">
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="inline-flex rounded-xl border border-hairline bg-subtle p-0.5 text-xs">
            {(
              [
                { id: 'all', zh: '全部作品', en: 'All' },
                { id: 'h3', zh: 'H3-Image', en: 'H3-Image' },
                { id: 'edit', zh: '多图修图', en: 'Edits' },
                { id: 'classic', zh: 'Anima / SDXL', en: 'Anima / SDXL' },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setGalleryFilter(tab.id)}
                className={`rounded-lg px-2.5 py-1 font-medium transition-colors cursor-pointer ${
                  galleryFilter === tab.id
                    ? 'bg-surface text-ink shadow-xs'
                    : 'text-muted hover:text-ink'
                }`}
              >
                {isZh ? tab.zh : tab.en}
              </button>
            ))}
          </div>

          <label className="hidden sm:inline-flex items-center gap-2 text-xs text-muted pl-1">
            <span>{isZh ? '印样密度' : 'Density'}</span>
            <input
              type="range"
              min={160}
              max={330}
              step={10}
              value={rowHeight}
              onChange={(e) => setRowHeight(Number(e.target.value))}
              className="w-20 accent-brand cursor-pointer"
            />
          </label>

          <span className="hidden md:inline-flex items-center gap-1 rounded-full border border-hairline bg-canvas px-2.5 py-0.5 text-[11px] text-muted">
            <Sparkle className="h-3 w-3 text-brand" />
            {isZh ? 'H3-Video 视频工坊 · 二期即将接入' : 'H3-Video · Phase 2 Next'}
          </span>
        </div>

        {/* Right: Pilot Light Compute Engine Pill + Shortcuts */}
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setComputeDrawerOpen(true)}
            title={isZh ? '打开算力引擎、抢卡顺序与定时开服设置 (快捷键 E)' : 'Open Compute Engine (E)'}
            className={`inline-flex items-center gap-2.5 rounded-full border px-3 py-1.5 text-xs transition-all cursor-pointer ${
              needsEngineRecovery
                ? 'border-danger/55 bg-danger-soft text-danger hover:border-danger'
                : isWarm
                  ? 'border-ok/40 bg-surface text-ink hover:border-ok'
                  : isHuntingOrWarming || isStoppingState
                    ? 'border-brand-border bg-brand-soft/45 text-brand hover:border-brand'
                    : 'border-hairline bg-surface text-secondary hover:border-border-strong hover:text-ink'
            }`}
          >
            <span className="relative flex h-2.5 w-2.5 shrink-0 items-center justify-center">
              {needsEngineRecovery ? (
                <span className="relative inline-flex h-2.5 w-2.5 rounded-full bg-danger" />
              ) : isWarm ? (
                <>
                  <span className="absolute inline-flex h-full w-full rounded-full bg-ok opacity-60 animate-status-halo" />
                  <span className="relative inline-flex h-2.5 w-2.5 rounded-full bg-ok" />
                </>
              ) : isHuntingOrWarming || isStoppingState ? (
                <CircleNotch className="h-3 w-3 animate-spin text-brand" />
              ) : (
                <span className="h-2.5 w-2.5 rounded-full border border-dashed border-muted" />
              )}
            </span>

            <span className="font-semibold">
              {!runtime?.configured
                ? isZh
                  ? '配置算力引擎'
                  : 'Setup Engine'
                : isErrorState
                  ? isZh
                    ? '算力异常 · 点击恢复'
                    : 'Engine Error · Recover'
                  : isAccountFrozen
                    ? isZh
                      ? '账号已冻结 · 点击核查'
                      : 'Account Frozen · Inspect'
                    : isWarm
                      ? (() => {
                          const pw = runtime.prewarm_status;
                          if (pw?.status === 'downloading') {
                            const pctTag = pw.percent != null ? ` ${pw.percent}%` : '';
                            return `${activeGpuLabel}${runtime.active_high_mem ? ' HM' : ''} · ${isZh ? `预热下载${pctTag}` : `Prewarm${pctTag}`}`;
                          }
                          if (pw?.status === 'loading') {
                            return `${activeGpuLabel}${runtime.active_high_mem ? ' HM' : ''} · ${isZh ? '载入显存' : 'Loading VRAM'}`;
                          }
                          return `${activeGpuLabel}${runtime.active_high_mem ? ' HM' : ''} · ${isZh ? '热卡就绪' : 'Warm'}`;
                        })()
                      : isHuntingOrWarming || isStoppingState
                        ? formatEndpointState(runtimeState, locale)
                        : schedBadge || (isZh ? '休眠 · 0 CU' : 'Sleeping · 0 CU')}
            </span>

            {runtime?.configured && (
              <span className="hidden sm:inline font-mono text-[11px] text-muted pl-2 border-l border-hairline tabular">
                {runtime.daily_estimated_cu.toFixed(1)}/{runtime.max_daily_cu.toFixed(0)} CU
              </span>
            )}
          </button>

          {canManageEndpoints && (
            <button
              type="button"
              onClick={() => setExternalApiModalOpen(true)}
              title={
                isZh
                  ? '查看外部绘图 API 地址、每次部署随机 API Key 与 Agent 接入指令'
                  : 'External Image API & Per-Deploy Random API Key'
              }
              className="inline-flex items-center gap-1.5 rounded-full border border-hairline bg-surface px-2.5 py-1.5 text-xs font-medium text-secondary hover:border-brand-border hover:text-brand transition-colors cursor-pointer"
            >
              <PlugsConnected className="h-3.5 w-3.5 text-brand" />
              <span className="hidden sm:inline">{isZh ? '外部 API' : 'API'}</span>
            </button>
          )}

          <button
            type="button"
            onClick={() => setActivePopover((p) => (p === 'help' ? null : 'help'))}
            aria-label={isZh ? '快捷键说明' : 'Keyboard shortcuts'}
            title={isZh ? '快捷键与手势' : 'Shortcuts'}
            className="flex h-8 w-8 items-center justify-center rounded-xl border border-hairline bg-surface text-muted hover:text-ink cursor-pointer"
          >
            <Keyboard className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Live Deploy / Hunting / Prewarm Progress Strip */}
      {!needsEngineRecovery &&
        runtime?.configured &&
        (isHuntingOrWarming ||
          (isWarm &&
            (runtime.prewarm_status?.status === 'downloading' ||
              runtime.prewarm_status?.status === 'loading'))) && (
          <div className="mb-3 rounded-xl border border-brand-border/80 bg-brand-soft/40 px-3.5 py-2.5 text-xs text-ink">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0 flex-1">
                <CircleNotch className="h-3.5 w-3.5 animate-spin text-brand shrink-0" />
                <span className="font-semibold text-brand shrink-0">
                  {runtime.prewarm_status?.status === 'downloading'
                    ? isZh
                      ? `模型预热下载 (${runtime.prewarm_status.file_index || 1}/${runtime.prewarm_status.file_total || '?'})`
                      : `Prewarming (${runtime.prewarm_status.file_index || 1}/${runtime.prewarm_status.file_total || '?'})`
                    : runtime.prewarm_status?.status === 'loading'
                      ? isZh
                        ? '正在将权重载入显存'
                        : 'Preloading into VRAM'
                      : runtimeState === 'hunting'
                        ? isZh
                          ? `后台蹲卡中 · 第 ${runtime.hunting_attempts || 1} 轮 (0 CU)`
                          : `Hunting · Round ${runtime.hunting_attempts || 1} (0 CU)`
                        : isZh
                          ? '正在冷启动部署远端 ComfyUI'
                          : 'Bootstrapping Remote ComfyUI'}
                </span>
                <span className="truncate font-mono text-[11px] text-secondary">
                  {runtime.prewarm_status?.detail ||
                    runtime.deploy_stage_detail ||
                    runtime.hunting_status_detail ||
                    ''}
                </span>
              </div>
              <Button
                variant="secondary"
                size="sm"
                onClick={() => setComputeDrawerOpen(true)}
                className="shrink-0"
              >
                {isZh ? '查看实时日志' : 'Live Logs'}
              </Button>
            </div>
            {runtime.prewarm_status &&
              (runtime.prewarm_status.status === 'downloading' ||
                runtime.prewarm_status.status === 'loading') && (
                <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-surface/80">
                  <div
                    className={`h-full rounded-full bg-brand transition-all duration-500 ${
                      runtime.prewarm_status.percent == null ? 'w-2/3 animate-pulse' : ''
                    }`}
                    style={
                      runtime.prewarm_status.percent != null
                        ? {
                            width: `${Math.max(3, Math.min(100, runtime.prewarm_status.percent))}%`,
                          }
                        : undefined
                    }
                  />
                </div>
              )}
          </div>
        )}

      {/* Engine Recovery Strip (when runtime is in error or backing account is frozen) */}
      {needsEngineRecovery && (
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-danger/40 bg-danger-soft px-3.5 py-2.5 text-xs text-danger">
          <div className="min-w-0 flex-1 space-y-0.5">
            <div className="font-semibold">
              {isErrorState && isAccountFrozen
                ? isZh
                  ? `算力引擎处于异常状态，且关联账号 ${backingAccount?.id} 已保护性冻结`
                  : `Compute engine is in error state and account ${backingAccount?.id} is frozen`
                : isErrorState
                  ? isZh
                    ? '算力引擎处于异常状态，需在算力引擎抽屉确认停机后恢复'
                    : 'Compute engine is in error state — confirm stopped in Compute Engine drawer to recover'
                  : isZh
                    ? `关联算力账号 ${backingAccount?.id} 当前处于冻结状态，核查无残留实例后即可一键解冻`
                    : `Backing account ${backingAccount?.id} is frozen — inspect and unfreeze in Compute Engine drawer`}
            </div>
            {runtime?.last_error && (
              <p className="truncate font-mono text-[11px] opacity-85">{runtime.last_error}</p>
            )}
          </div>
          <Button
            variant="secondary"
            size="sm"
            onClick={() => setComputeDrawerOpen(true)}
            className="shrink-0"
          >
            {isZh ? '打开算力引擎恢复' : 'Open Engine & Recover'}
          </Button>
        </div>
      )}

      {/* Recent Failed Tasks Strip (concise & non-intrusive) */}
      {recentFailedTasks.length > 0 && (
        <div className="mb-3 space-y-1.5">
          {recentFailedTasks.map((t) => (
            <div
              key={t.id}
              className="flex items-center justify-between gap-2 rounded-xl border border-danger/35 bg-danger-soft px-3 py-2 text-xs text-danger"
            >
              <span className="truncate">
                <strong>{t.preset_id}</strong>: {t.error_message || t.error_code || 'Generation failed'}
              </span>
              <span className="font-mono text-[10px] opacity-75 shrink-0">{t.id}</span>
            </div>
          ))}
        </div>
      )}

      {/* Compare Mode Banner */}
      {comparePendingA && (
        <div className="mb-3 flex items-center justify-between gap-2 rounded-xl border border-brand-border bg-brand-soft/60 px-3.5 py-2 text-xs text-brand">
          <span className="flex items-center gap-1.5 font-medium">
            <Columns className="h-4 w-4" />
            {isZh
              ? `已选定 A 图 (#${comparePendingA.asset.seed}) — 请点击另一张作品的「对比」开启 A/B 分屏放大镜`
              : `Selected A (#${comparePendingA.asset.seed}) — click Compare on another print.`}
          </span>
          <button
            type="button"
            onClick={() => setComparePendingA(null)}
            className="rounded-md px-2 py-0.5 hover:bg-brand/10 cursor-pointer"
          >
            {isZh ? '取消' : 'Cancel'}
          </button>
        </div>
      )}

      {/* Contact-Sheet Gallery Owning 90% of Viewport */}
      {galleryQ.isError ? (
        <div className="rounded-2xl border border-danger/40 bg-surface p-6 flex items-center justify-between gap-3">
          <span className="text-xs text-danger">
            {isZh
              ? `加载永久看片台失败：${galleryQ.error instanceof Error ? galleryQ.error.message : String(galleryQ.error)}`
              : `Failed to load gallery: ${galleryQ.error instanceof Error ? galleryQ.error.message : String(galleryQ.error)}`}
          </span>
          <Button variant="secondary" size="sm" onClick={() => void galleryQ.refetch()}>
            {isZh ? '重试' : 'Retry'}
          </Button>
        </div>
      ) : activeTasks.length === 0 && flatPrints.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-hairline bg-surface/60 py-20 px-6">
          <EmptyState
            title={isZh ? '看片台还是空的' : 'Your light table is empty'}
            description={
              isZh
                ? '在下方悬浮配方条写下画面描述并点击「冲洗」，生成的原图与完整配方（模型、LoRA、Seed）都会永久存档于此，关机 0 CU 后依然随时可浏览与复刻。'
                : 'Describe an image in the floating recipe dock below and hit Develop. Every print and recipe is archived permanently even when the GPU sleeps at 0 CU.'
            }
          />
        </div>
      ) : (
        <div className="space-y-4">
          <div
            className="studio-sheet"
            style={{ '--row': `${rowHeight}px` } as CSSProperties}
          >
            {/* In-Place Developing Cards for Active Async Tasks */}
            {activeTasks.map((task) => {
              const pct =
                task.progress_total > 0
                  ? Math.min(100, Math.round((task.progress_step / task.progress_total) * 100))
                  : 12;
              return (
                <div
                  key={task.id}
                  style={{ '--ar': 1 } as CSSProperties}
                  className="studio-print relative rounded-lg overflow-hidden bg-[#0c0e14] border border-brand-border/60 shadow-sm studio-dev-liquid"
                >
                  <div
                    className="absolute inset-0 pointer-events-none"
                    style={{
                      background:
                        'radial-gradient(120% 85% at 50% 110%, rgba(220,38,38,0.22), transparent 65%)',
                    }}
                  />
                  <button
                    type="button"
                    onClick={() => void handleCancelTask(task.id)}
                    title={isZh ? '取消此显影任务' : 'Cancel task'}
                    aria-label={isZh ? '取消此显影任务' : 'Cancel task'}
                    className="absolute right-2 top-2 z-10 flex h-7 w-7 items-center justify-center rounded-full bg-black/60 text-white hover:bg-danger cursor-pointer transition-colors"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                  <div className="relative z-10 flex h-full flex-col justify-between p-3 text-white">
                    <div className="flex items-center gap-1.5 pr-8">
                      <CircleNotch className="h-3.5 w-3.5 animate-spin text-brand shrink-0" />
                      <span className="truncate font-mono text-[11px] font-semibold">
                        {task.preset_id}
                      </span>
                    </div>
                    <div className="space-y-1.5">
                      <p className="text-xs text-white/85 line-clamp-2 leading-snug">
                        {task.prompt}
                      </p>
                      <div className="flex items-center justify-between text-[11px] font-mono text-white/75">
                        <span>{formatTaskStage(task.status, isZh)}</span>
                        <span>
                          {task.status === 'downloading'
                            ? task.progress_detail || 'HF...'
                            : `${Math.max(8, pct)}%`}
                        </span>
                      </div>
                      <div className="h-1 w-full overflow-hidden rounded-full bg-white/15">
                        <div
                          className={`h-full rounded-full transition-all duration-300 ${
                            task.status === 'downloading'
                              ? 'bg-amber-400 animate-pulse w-2/3'
                              : 'bg-white'
                          }`}
                          style={
                            task.status === 'downloading'
                              ? undefined
                              : { width: `${Math.max(8, pct)}%` }
                          }
                        />
                      </div>
                    </div>
                  </div>
                </div>
              );
            })}

            {/* Completed Contact-Sheet Prints */}
            {flatPrints.map((item) => {
              const ar =
                item.asset.width > 0 && item.asset.height > 0
                  ? Math.max(0.55, Math.min(1.9, item.asset.width / item.asset.height))
                  : 1;
              const isMarkedA = comparePendingA?.key === item.key;
              return (
                <div
                  key={item.key}
                  draggable
                  onDragStart={() => setDraggingPrint(item)}
                  onDragEnd={() => {
                    setDraggingPrint(null);
                    setDockDragOver(false);
                  }}
                  style={{ '--ar': ar } as CSSProperties}
                  className={`studio-print group relative rounded-lg overflow-hidden bg-subtle transition-transform duration-300 hover:-translate-y-0.5 ${
                    isMarkedA
                      ? 'ring-2 ring-brand shadow-lg'
                      : 'ring-1 ring-black/10 dark:ring-white/10 hover:shadow-xl'
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => {
                      setLoupeItem(item);
                      setCompareB(null);
                    }}
                    className="block h-full w-full cursor-zoom-in"
                    aria-label={item.gen.prompt}
                  >
                    <AuthStudioImage
                      client={client}
                      url={item.asset.url}
                      alt={item.gen.prompt}
                      className="h-full w-full object-cover transition-transform duration-500 group-hover:scale-[1.03]"
                    />
                  </button>

                  {/* Top subtle glass pills (on hover) */}
                  <div className="pointer-events-none absolute inset-x-2 top-2 flex items-center justify-between gap-1.5 opacity-0 group-hover:opacity-100 group-focus-within:opacity-100 transition-opacity">
                    <span className="rounded-full bg-black/60 px-2 py-0.5 font-mono text-[10.5px] text-white backdrop-blur-md border border-white/15 truncate">
                      {item.gen.preset_id}
                      {item.gen.mode !== 'txt2img' ? ` · ${item.gen.mode}` : ''}
                    </span>
                    <span className="rounded-full bg-black/60 px-2 py-0.5 font-mono text-[10.5px] text-white/90 backdrop-blur-md border border-white/15 shrink-0">
                      #{item.asset.seed}
                    </span>
                  </div>

                  {/* Persistent A-compare marker if selected */}
                  {isMarkedA && (
                    <span className="pointer-events-none absolute left-2 top-2 rounded-full bg-brand px-2 py-0.5 font-mono text-[10px] font-bold text-white shadow">
                      A
                    </span>
                  )}

                  {/* Bottom hover action verbs */}
                  <div className="absolute inset-x-0 bottom-0 flex flex-wrap items-center justify-center gap-1 px-2 pb-2 pt-7 bg-gradient-to-t from-black/70 via-black/30 to-transparent opacity-0 translate-y-1 group-hover:opacity-100 group-hover:translate-y-0 group-focus-within:opacity-100 group-focus-within:translate-y-0 transition-all">
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        handleQuickCompare(item);
                      }}
                      className="rounded-full bg-black/60 hover:bg-brand px-2.5 py-1 text-[11px] text-white border border-white/15 backdrop-blur-md cursor-pointer transition-colors"
                    >
                      {isMarkedA ? (isZh ? '已选A' : 'A ✓') : isZh ? '对比' : 'Compare'}
                    </button>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        void handlePromotePrintAsReference(item.gen, item.asset);
                      }}
                      className="rounded-full bg-black/60 hover:bg-brand px-2.5 py-1 text-[11px] text-white border border-white/15 backdrop-blur-md cursor-pointer transition-colors"
                    >
                      {isZh ? '参考' : 'Ref'}
                    </button>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        handleReuseSettings(item.gen, item.asset);
                      }}
                      className="rounded-full bg-black/60 hover:bg-brand px-2.5 py-1 text-[11px] text-white border border-white/15 backdrop-blur-md cursor-pointer transition-colors"
                    >
                      {isZh ? '复用' : 'Reuse'}
                    </button>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        void handleDownloadAsset(item.gen, item.asset);
                      }}
                      title={isZh ? '下载原图' : 'Download'}
                      aria-label={isZh ? '下载原图' : 'Download image'}
                      className="rounded-full bg-black/60 hover:bg-brand p-1.5 text-white border border-white/15 backdrop-blur-md cursor-pointer transition-colors"
                    >
                      <DownloadSimple className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        setPendingDeleteGen(item.gen);
                      }}
                      title={
                        item.gen.images.length > 1
                          ? isZh
                            ? `删除整批 ${item.gen.images.length} 张图片`
                            : `Delete batch (${item.gen.images.length})`
                          : isZh
                            ? '删除图片'
                            : 'Delete image'
                      }
                      aria-label={
                        item.gen.images.length > 1
                          ? isZh
                            ? `删除整批 ${item.gen.images.length} 张图片`
                            : `Delete batch of ${item.gen.images.length} images`
                          : isZh
                            ? '删除图片'
                            : 'Delete image'
                      }
                      className="rounded-full bg-black/60 hover:bg-danger p-1.5 text-white border border-white/15 backdrop-blur-md cursor-pointer transition-colors"
                    >
                      <Trash className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>

          {/* Pagination */}
          {(galleryPage > 0 || hasMoreGallery) && (
            <div className="flex items-center justify-center gap-3 pt-2 text-xs">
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
      )}

      {/* ============================================================
          Floating Frosted-Glass「句式配方条」Dock (Opus 5.5)
         ============================================================ */}
      <div
        ref={dockRef}
        onDragOver={(e) => {
          e.preventDefault();
          setDockDragOver(true);
        }}
        onDragLeave={() => setDockDragOver(false)}
        onDrop={(e) => void handleDockDrop(e)}
        className={`fixed left-1/2 lg:left-[calc(50%+112px)] bottom-4 -translate-x-1/2 z-40 rounded-[20px] border studio-glass p-3 shadow-2xl transition-all ${
          promptExpanded
            ? 'w-[min(1040px,calc(100vw-24px))] lg:w-[min(1040px,calc(100vw-250px))]'
            : 'w-[min(920px,calc(100vw-24px))] lg:w-[min(920px,calc(100vw-260px))]'
        } ${
          dockDragOver
            ? 'border-brand ring-4 ring-brand-soft'
            : 'border-border-strong'
        }`}
      >
        {/* Drag-and-Drop Overlay Deck */}
        {(draggingPrint || dockDragOver) && (
          <div className="absolute left-1/2 -top-14 -translate-x-1/2 flex items-center gap-2 rounded-2xl border border-brand-border studio-glass px-4 py-2 text-xs font-medium text-brand shadow-xl pointer-events-none">
            <UploadSimple className="h-4 w-4" />
            <span>
              {isZh
                ? `松手放入参考槽（当前模型最多支持 ${maxRefImages} 张参考图）`
                : `Drop to attach as reference (max ${maxRefImages})`}
            </span>
          </div>
        )}

        {/* Anchored Popovers */}
        {activePopover && (
          <div className="absolute left-3 right-3 sm:left-4 sm:right-auto bottom-[calc(100%+10px)] z-50 sm:w-[440px] max-h-[min(65vh,520px)] overflow-y-auto rounded-2xl border border-border-strong bg-elevated p-4 shadow-2xl animate-popover-in space-y-3">
            {/* MODEL POPOVER */}
            {activePopover === 'model' && (
              <>
                <div className="flex items-center justify-between">
                  <div>
                    <h4 className="text-xs font-semibold text-ink">
                      {isZh ? '选择创作模型' : 'Choose Model'}
                    </h4>
                    <p className="text-[11px] text-muted">
                      {isZh
                        ? '热卡动态切换，无需重启 GPU。内置 + 自定义 HF 模型统一调度。'
                        : 'Hot-dispatched on warm GPU without restart.'}
                    </p>
                  </div>
                  {canManageEndpoints && (
                    <button
                      type="button"
                      onClick={() => setShowRegModel((v) => !v)}
                      className="rounded-lg border border-brand-border bg-brand-soft/60 px-2 py-1 text-[11px] font-medium text-brand hover:bg-brand-soft cursor-pointer"
                    >
                      {showRegModel ? (isZh ? '收起' : 'Close') : isZh ? '+ 注册 HF 模型' : '+ Add HF'}
                    </button>
                  )}
                </div>

                {showRegModel && canManageEndpoints && (
                  <div className="rounded-xl border border-hairline bg-canvas p-2.5 space-y-2">
                    <div className="grid grid-cols-2 gap-2">
                      <input
                        type="text"
                        placeholder={isZh ? '唯一 ID (my-h3)' : 'Slug ID'}
                        value={newModelId}
                        onChange={(e) => setNewModelId(e.target.value)}
                        className="h-8 rounded-lg border border-hairline bg-surface px-2 font-mono text-xs text-ink"
                      />
                      <input
                        type="text"
                        placeholder={isZh ? '显示名称' : 'Display name'}
                        value={newModelName}
                        onChange={(e) => setNewModelName(e.target.value)}
                        className="h-8 rounded-lg border border-hairline bg-surface px-2 text-xs text-ink"
                      />
                      <select
                        value={newModelFamily}
                        onChange={(e) => setNewModelFamily(e.target.value as MediaFamily)}
                        className="h-8 rounded-lg border border-hairline bg-surface px-2 text-xs text-ink"
                      >
                        {MEDIA_FAMILY_OPTIONS.map((f) => (
                          <option key={f.id} value={f.id}>
                            {f.label}
                          </option>
                        ))}
                      </select>
                      <input
                        type="number"
                        step={0.5}
                        min={0.5}
                        max={100}
                        placeholder="GiB"
                        value={newModelSizeGib}
                        onChange={(e) => setNewModelSizeGib(e.target.value)}
                        className="h-8 rounded-lg border border-hairline bg-surface px-2 font-mono text-xs text-ink"
                      />
                      <input
                        type="text"
                        placeholder="HF repo (org/repo)"
                        value={newModelRepo}
                        onChange={(e) => setNewModelRepo(e.target.value)}
                        className="h-8 rounded-lg border border-hairline bg-surface px-2 font-mono text-xs text-ink"
                      />
                      <input
                        type="text"
                        placeholder="file (*.safetensors)"
                        value={newModelFile}
                        onChange={(e) => setNewModelFile(e.target.value)}
                        className="h-8 rounded-lg border border-hairline bg-surface px-2 font-mono text-xs text-ink"
                      />
                    </div>
                    <div className="flex justify-end">
                      <Button
                        variant="primary"
                        size="sm"
                        disabled={
                          catalogBusy ||
                          !newModelId.trim() ||
                          !newModelName.trim() ||
                          !newModelRepo.trim() ||
                          !newModelFile.trim()
                        }
                        onClick={() => void handleCreateCustomModel()}
                      >
                        {isZh ? '注册并选用' : 'Register & Use'}
                      </Button>
                    </div>
                  </div>
                )}

                <div className="space-y-1">
                  {presets.map((p) => {
                    const selected = p.id === selectedPreset?.id;
                    return (
                      <div
                        key={p.id}
                        className={`flex items-start justify-between gap-2 rounded-xl border p-2.5 transition-colors ${
                          selected
                            ? 'border-brand-border bg-brand-soft/60'
                            : 'border-transparent hover:bg-subtle'
                        }`}
                      >
                        <button
                          type="button"
                          onClick={() => handleSelectPreset(p)}
                          className="flex-1 text-left min-w-0 cursor-pointer"
                        >
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="text-xs font-semibold text-ink">{p.display_name}</span>
                            {p.source === 'custom' && (
                              <Badge tone="neutral">{isZh ? '自定义' : 'Custom'}</Badge>
                            )}
                            {(p.max_reference_images ?? 1) > 1 && (
                              <Badge tone="brand">
                                {isZh ? `${p.max_reference_images}图修图` : `${p.max_reference_images}-Ref`}
                              </Badge>
                            )}
                            {p.accelerator_fit === 'incompatible' && (
                              <Badge tone="danger">{isZh ? '卡型不兼容' : 'Incompat'}</Badge>
                            )}
                            {p.accelerator_fit === 'risky' && (
                              <Badge tone="warn">{isZh ? 'High-RAM' : 'High-RAM'}</Badge>
                            )}
                          </div>
                          <p className="mt-0.5 text-[11px] text-muted line-clamp-2">{p.description}</p>
                        </button>
                        <div className="flex flex-col items-end gap-1 shrink-0">
                          <span className="font-mono text-[10.5px] text-muted">
                            {p.default_steps}st · {p.weights_gib}G
                          </span>
                          {p.source === 'custom' && canManageEndpoints && (
                            <button
                              type="button"
                              disabled={catalogBusy}
                              onClick={() => void handleDeleteCustomModel(p.id)}
                              aria-label={`Delete ${p.id}`}
                              className="rounded p-1 text-muted hover:text-danger cursor-pointer"
                            >
                              <Trash className="h-3.5 w-3.5" />
                            </button>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </>
            )}

            {/* STEPS / CFG / NEGATIVE PROMPT POPOVER */}
            {activePopover === 'params' && (
              <div className="space-y-3">
                <h4 className="text-xs font-semibold text-ink">
                  {isZh ? '显影精细参数' : 'Fine Parameters'}
                </h4>
                <div className="grid grid-cols-2 gap-2.5">
                  <label className="block space-y-1">
                    <span className="text-[11px] text-secondary">Steps</span>
                    <input
                      type="number"
                      min={1}
                      max={80}
                      value={stepsInput}
                      onChange={(e) => setStepsInput(e.target.value)}
                      placeholder={String(selectedPreset?.default_steps ?? 6)}
                      className="h-8 w-full rounded-lg border border-hairline bg-canvas px-2.5 font-mono text-xs text-ink"
                    />
                  </label>
                  <label className="block space-y-1">
                    <span className="text-[11px] text-secondary">CFG</span>
                    <input
                      type="number"
                      min={0}
                      max={20}
                      step={0.5}
                      value={cfgInput}
                      onChange={(e) => setCfgInput(e.target.value)}
                      placeholder={String(selectedPreset?.default_cfg ?? 1.0)}
                      className="h-8 w-full rounded-lg border border-hairline bg-canvas px-2.5 font-mono text-xs text-ink"
                    />
                  </label>
                </div>
                {refFiles.length > 0 && (!supportsInstructionEdit || editMode === 'img2img') && (
                  <label className="block space-y-1">
                    <div className="flex justify-between text-[11px] text-secondary">
                      <span>{isZh ? '重绘幅度 (Denoise)' : 'Denoise'}</span>
                      <span className="font-mono">{denoise.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={0.1}
                      max={1.0}
                      step={0.05}
                      value={denoise}
                      onChange={(e) => setDenoise(Number(e.target.value))}
                      className="w-full accent-brand"
                    />
                  </label>
                )}
                <label className="block space-y-1">
                  <span className="text-[11px] text-secondary">
                    {isZh ? '负向提示词 (留空用模型默认)' : 'Negative Prompt'}
                  </span>
                  <input
                    type="text"
                    value={negativePrompt}
                    onChange={(e) => setNegativePrompt(e.target.value)}
                    placeholder={selectedPreset?.default_negative_prompt || 'worst quality, low quality...'}
                    className="h-8 w-full rounded-lg border border-hairline bg-canvas px-2.5 text-xs text-ink"
                  />
                </label>
              </div>
            )}

            {/* COUNT POPOVER */}
            {activePopover === 'count' && (
              <div className="space-y-2.5">
                <h4 className="text-xs font-semibold text-ink">
                  {isZh ? '单次冲洗张数' : 'Batch Size'}
                </h4>
                <div className="grid grid-cols-4 gap-2">
                  {[1, 2, 3, 4].map((n) => (
                    <button
                      key={n}
                      type="button"
                      onClick={() => {
                        setBatchSize(n);
                        setActivePopover(null);
                      }}
                      className={`flex flex-col items-center rounded-xl border py-3 font-mono text-base font-semibold cursor-pointer transition-colors ${
                        batchSize === n
                          ? 'border-brand bg-brand-soft text-brand'
                          : 'border-hairline bg-canvas text-ink hover:border-brand/50'
                      }`}
                    >
                      <span>{n}</span>
                      <span className="text-[10px] font-sans font-normal text-muted">
                        {isZh ? '张' : 'img'}
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            )}

            {/* VISUAL ASPECT RATIO POPOVER */}
            {activePopover === 'ratio' && (
              <div className="space-y-2.5">
                <h4 className="text-xs font-semibold text-ink">
                  {isZh ? '画幅与分辨率' : 'Aspect Ratio & Size'}
                </h4>
                {supportsPromptExpand && (
                  <p className="text-[11px] text-muted">
                    {isZh
                      ? 'H3-Image 为 32× 压缩原生 4K 模型：推荐 9.6 MP（3104×3104）或 16 MP（4096×4096），超 4 MP 自动分块 VAE 解码防爆显存。'
                      : 'H3-Image uses 32× compression: 9.6 MP – 16 MP gives sharpest detail (auto tiled VAE decode above 4 MP).'}
                  </p>
                )}
                <div className="grid grid-cols-3 gap-2">
                  {sizeOptions.map((opt) => {
                    const ar = opt.w / opt.h;
                    const bw = ar >= 1 ? 30 : Math.round(30 * ar);
                    const bh = ar >= 1 ? Math.round(30 / ar) : 30;
                    const mp = (opt.w * opt.h) / 1_000_000;
                    const active = opt.id === size;
                    return (
                      <button
                        key={opt.id}
                        type="button"
                        onClick={() => {
                          setSize(opt.id);
                          setActivePopover(null);
                        }}
                        className={`flex flex-col items-center gap-1 rounded-xl border py-2 px-1 cursor-pointer transition-colors ${
                          active
                            ? 'border-brand bg-brand-soft text-brand'
                            : 'border-hairline bg-canvas text-secondary hover:border-brand/40 hover:text-ink'
                        }`}
                      >
                        <span
                          className="block rounded-[3px] border-[1.5px] border-current opacity-80"
                          style={{ width: `${bw}px`, height: `${bh}px` }}
                        />
                        <span className="text-xs font-semibold">{opt.label}</span>
                        <span className="font-mono text-[10px] text-muted">{opt.id}</span>
                        {mp >= 4.0 && (
                          <span className="rounded bg-subtle px-1 py-0.5 font-mono text-[9px] text-secondary">
                            {mp.toFixed(1)} MP
                          </span>
                        )}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {/* LORA POPOVER */}
            {activePopover === 'lora' && (
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <div>
                    <h4 className="text-xs font-semibold text-ink">
                      {isZh
                        ? `LoRA 风格叠加 (${selectedPreset?.family ?? 'image'})`
                        : `LoRAs (${selectedPreset?.family ?? 'image'})`}
                    </h4>
                    <p className="text-[11px] text-muted">
                      {isZh
                        ? '强度 -2.00 ~ +2.00，支持 0.00 临时静音；双击滑杆归零。'
                        : 'Strength -2.00..+2.00 (0.00 mutes while keeping mounted).'}
                    </p>
                  </div>
                  {canManageEndpoints && (
                    <button
                      type="button"
                      onClick={() => setShowRegLora((v) => !v)}
                      className="rounded-lg border border-brand-border bg-brand-soft/60 px-2 py-1 text-[11px] font-medium text-brand hover:bg-brand-soft cursor-pointer"
                    >
                      {showRegLora ? (isZh ? '收起' : 'Close') : isZh ? '+ 添加 LoRA' : '+ Add LoRA'}
                    </button>
                  )}
                </div>

                {showRegLora && canManageEndpoints && (
                  <div className="rounded-xl border border-hairline bg-canvas p-2.5 space-y-2">
                    <div className="flex items-center gap-1 rounded-lg bg-surface p-0.5 border border-hairline">
                      {(
                        [
                          { id: 'upload', zh: '本地上传', en: 'Upload' },
                          { id: 'url', zh: 'HTTPS 直链', en: 'Direct URL' },
                          { id: 'huggingface', zh: 'Hugging Face', en: 'HF Repo' },
                        ] as const
                      ).map((tab) => (
                        <button
                          key={tab.id}
                          type="button"
                          onClick={() => setNewLoraSource(tab.id)}
                          className={`flex-1 rounded-md py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                            newLoraSource === tab.id
                              ? 'bg-brand text-white'
                              : 'text-secondary hover:text-ink'
                          }`}
                        >
                          {isZh ? tab.zh : tab.en}
                        </button>
                      ))}
                    </div>

                    {newLoraSource === 'upload' && (
                      <div className="space-y-1">
                        <label className="flex items-center justify-between gap-2 rounded-lg border border-dashed border-hairline bg-surface px-2.5 py-2 text-xs text-secondary hover:border-brand focus-within:border-brand focus-within:ring-2 focus-within:ring-brand/30 cursor-pointer">
                          <span className="truncate">
                            {newLoraUploadFile
                              ? `${newLoraUploadFile.name} (${(newLoraUploadFile.size / (1024 * 1024)).toFixed(1)} MB)`
                              : isZh
                                ? '点击选择本地 .safetensors 文件（最大 600 MB）'
                                : 'Choose local .safetensors file (max 600 MB)'}
                          </span>
                          <input
                            type="file"
                            accept=".safetensors"
                            className="sr-only"
                            onChange={(e) => handlePickLoraFile(e.target.files?.[0] ?? null)}
                          />
                        </label>
                        <p className="text-[10.5px] leading-relaxed text-muted">
                          {isZh
                            ? '文件会持久化保存在你自己的服务器磁盘上，换卡或重启容器后可直接复用，无需重复上传。'
                            : 'Saved persistently on your server disk and reused across GPU swaps without re-uploading.'}
                        </p>
                      </div>
                    )}

                    <div className="grid grid-cols-2 gap-2">
                      <input
                        type="text"
                        placeholder={isZh ? '唯一 ID (ink-style)' : 'Slug ID'}
                        value={newLoraId}
                        onChange={(e) => setNewLoraId(e.target.value)}
                        className="h-8 rounded-lg border border-hairline bg-surface px-2 font-mono text-xs text-ink"
                      />
                      <input
                        type="text"
                        placeholder={isZh ? '显示名称' : 'Display name'}
                        value={newLoraName}
                        onChange={(e) => setNewLoraName(e.target.value)}
                        className="h-8 rounded-lg border border-hairline bg-surface px-2 text-xs text-ink"
                      />
                      {newLoraSource === 'huggingface' && (
                        <>
                          <input
                            type="text"
                            placeholder="HF repo (org/repo)"
                            value={newLoraRepo}
                            onChange={(e) => setNewLoraRepo(e.target.value)}
                            className="h-8 rounded-lg border border-hairline bg-surface px-2 font-mono text-xs text-ink"
                          />
                          <input
                            type="text"
                            placeholder="file (*.safetensors)"
                            value={newLoraFile}
                            onChange={(e) => setNewLoraFile(e.target.value)}
                            className="h-8 rounded-lg border border-hairline bg-surface px-2 font-mono text-xs text-ink"
                          />
                        </>
                      )}
                      {newLoraSource === 'url' && (
                        <>
                          <input
                            type="url"
                            placeholder="https://... (*.safetensors 或下载直链)"
                            value={newLoraUrl}
                            onChange={(e) => setNewLoraUrl(e.target.value)}
                            className="col-span-2 h-8 rounded-lg border border-hairline bg-surface px-2 font-mono text-xs text-ink"
                          />
                          <input
                            type="text"
                            placeholder={isZh ? '可选文件名 (my_lora.safetensors)' : 'Optional filename'}
                            value={newLoraFile}
                            onChange={(e) => setNewLoraFile(e.target.value)}
                            className="col-span-2 h-8 rounded-lg border border-hairline bg-surface px-2 font-mono text-xs text-ink"
                          />
                        </>
                      )}
                    </div>
                    {newLoraSource === 'url' && (
                      <p className="text-[10.5px] leading-relaxed text-muted">
                        {isZh
                          ? '请粘贴真实的 .safetensors 下载直链（非网页详情页）；若 Civitai/CivArchive 触发 Cloudflare 拦截，建议先下载再用「本地上传」。'
                          : 'Paste a direct .safetensors HTTPS download URL (not a webpage); use Upload if the host has Cloudflare checks.'}
                      </p>
                    )}
                    <div className="flex items-center justify-between gap-2">
                      <label className="inline-flex items-center gap-1.5 text-[11px] text-secondary">
                        <span>{isZh ? '默认强度' : 'Strength'}</span>
                        <input
                          type="number"
                          min={-2}
                          max={2}
                          step={0.05}
                          value={newLoraStrength}
                          onChange={(e) => setNewLoraStrength(e.target.value)}
                          className="h-7 w-20 rounded-lg border border-hairline bg-surface px-2 font-mono text-xs text-ink"
                        />
                      </label>
                      <Button
                        variant="primary"
                        size="sm"
                        disabled={
                          catalogBusy ||
                          !newLoraId.trim() ||
                          !newLoraName.trim() ||
                          (newLoraSource === 'upload' && !newLoraUploadFile) ||
                          (newLoraSource === 'url' && !newLoraUrl.trim()) ||
                          (newLoraSource === 'huggingface' && (!newLoraRepo.trim() || !newLoraFile.trim()))
                        }
                        onClick={() => void handleCreateCustomLora()}
                      >
                        {catalogBusy
                          ? isZh
                            ? '处理中…'
                            : 'Saving…'
                          : newLoraSource === 'upload'
                            ? isZh
                              ? '上传并挂载'
                              : 'Upload & Mount'
                            : isZh
                              ? '注册并挂载'
                              : 'Add & Mount'}
                      </Button>
                    </div>
                  </div>
                )}

                {matchingLoras.length === 0 ? (
                  <p className="text-xs text-muted py-2">
                    {allLoras.length > 0
                      ? isZh
                        ? `当前模型家族暂无 LoRA（服务器其他模型家族中已保存 ${allLoras.length} 个 LoRA）。`
                        : `No LoRAs for this model family (${allLoras.length} saved under other families).`
                      : isZh
                        ? '当前模型家族尚未添加 LoRA，点击右上角「+ 添加 LoRA」支持本地上传、HTTPS 直链或 HF 仓库热加载。'
                        : 'No LoRAs added for this model family yet.'}
                  </p>
                ) : (
                  <div className="space-y-2">
                    {matchingLoras.map((lr) => {
                      const mounted = selectedLoras.find((x) => x.lora_id === lr.id);
                      const isConfirmingDel = confirmDeleteLoraId === lr.id;
                      const sizeMb = Math.max(1, Math.round((lr.size_gib || 0) * 1024));
                      const srcLabel =
                        lr.source_type === 'upload'
                          ? isZh
                            ? `已存服务器 · ${sizeMb}MB`
                            : `Server · ${sizeMb}MB`
                          : lr.source_type === 'url'
                            ? isZh
                              ? '直链'
                              : 'URL'
                            : 'HF';
                      return (
                        <div
                          key={lr.id}
                          className={`rounded-xl border p-2.5 space-y-2 ${
                            mounted ? 'border-brand-border bg-brand-soft/40' : 'border-hairline bg-canvas'
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <button
                              type="button"
                              onClick={() => toggleLora(lr)}
                              className="inline-flex items-center gap-1.5 text-left text-xs font-semibold text-ink hover:text-brand cursor-pointer min-w-0"
                            >
                              <span className="truncate">
                                {mounted ? '✓ ' : '+ '}
                                {lr.display_name}
                              </span>
                              <span className="shrink-0 rounded bg-subtle px-1 py-0.5 font-mono text-[9.5px] font-medium text-muted">
                                {srcLabel}
                              </span>
                            </button>
                            <div className="flex items-center gap-1.5 shrink-0">
                              {mounted && (
                                <span
                                  className={`font-mono text-xs font-semibold ${
                                    mounted.strength < 0
                                      ? 'text-danger'
                                      : mounted.strength === 0
                                        ? 'text-muted line-through'
                                        : 'text-brand'
                                  }`}
                                >
                                  {mounted.strength >= 0 ? `+${mounted.strength.toFixed(2)}` : mounted.strength.toFixed(2)}
                                </span>
                              )}
                              <button
                                type="button"
                                onClick={() => toggleLora(lr)}
                                className={`rounded-md border px-1.5 py-0.5 text-[10.5px] font-medium cursor-pointer transition-colors ${
                                  mounted
                                    ? 'border-brand-border bg-surface text-brand hover:bg-brand-soft'
                                    : 'border-hairline bg-surface text-secondary hover:border-brand-border hover:text-brand'
                                }`}
                              >
                                {mounted
                                  ? isZh
                                    ? '卸载'
                                    : 'Unmount'
                                  : isZh
                                    ? '挂载'
                                    : 'Mount'}
                              </button>
                              {canManageEndpoints && !isConfirmingDel && (
                                <button
                                  type="button"
                                  disabled={catalogBusy}
                                  onClick={() => setConfirmDeleteLoraId(lr.id)}
                                  title={
                                    isZh
                                      ? '从服务器永久删除该 LoRA（如只想本次不用请点「卸载」）'
                                      : 'Permanently delete from server (use Unmount to keep file)'
                                  }
                                  aria-label={`Delete LoRA ${lr.id}`}
                                  className="rounded p-1 text-muted hover:text-danger cursor-pointer"
                                >
                                  <Trash className="h-3.5 w-3.5" />
                                </button>
                              )}
                            </div>
                          </div>
                          {isConfirmingDel && canManageEndpoints && (
                            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-danger/35 bg-danger-soft/60 px-2.5 py-1.5 text-[11px]">
                              <span className="text-danger">
                                {lr.source_type === 'upload'
                                  ? isZh
                                    ? '将从服务器磁盘永久删除该文件，确定？'
                                    : 'Permanently delete file from server disk?'
                                  : isZh
                                    ? '确定永久移除此 LoRA 记录？'
                                    : 'Permanently remove this LoRA entry?'}
                              </span>
                              <div className="flex items-center gap-1.5">
                                <button
                                  type="button"
                                  disabled={catalogBusy}
                                  onClick={() => setConfirmDeleteLoraId(null)}
                                  className="rounded border border-hairline bg-surface px-2 py-0.5 text-secondary hover:text-ink cursor-pointer"
                                >
                                  {isZh ? '取消' : 'Cancel'}
                                </button>
                                <button
                                  type="button"
                                  disabled={catalogBusy}
                                  onClick={() => void handleDeleteCustomLora(lr.id)}
                                  className="rounded bg-danger px-2 py-0.5 font-medium text-white hover:opacity-90 cursor-pointer"
                                >
                                  {isZh ? '确认删除' : 'Delete'}
                                </button>
                              </div>
                            </div>
                          )}
                          {mounted && (
                            <input
                              type="range"
                              min={-2}
                              max={2}
                              step={0.05}
                              value={mounted.strength}
                              onDoubleClick={() =>
                                setSelectedLoras((prev) =>
                                  prev.map((x) => (x.lora_id === lr.id ? { ...x, strength: 0 } : x))
                                )
                              }
                              onChange={(e) => {
                                const val = Number(e.target.value);
                                setSelectedLoras((prev) =>
                                  prev.map((x) => (x.lora_id === lr.id ? { ...x, strength: val } : x))
                                );
                              }}
                              className="w-full accent-brand"
                            />
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            )}

            {/* SEED POPOVER */}
            {activePopover === 'seed' && (
              <div className="space-y-2.5">
                <h4 className="text-xs font-semibold text-ink">{isZh ? '随机种子 (Seed)' : 'Seed'}</h4>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setSeedInput('')}
                    className={`rounded-lg border px-3 py-1 text-xs cursor-pointer ${
                      !seedInput.trim()
                        ? 'border-brand bg-brand-soft text-brand font-medium'
                        : 'border-hairline bg-canvas text-secondary'
                    }`}
                  >
                    {isZh ? '每次随机' : 'Random'}
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      setSeedInput(String(Math.floor(Math.random() * 2_000_000_000)))
                    }
                    className={`inline-flex items-center gap-1 rounded-lg border px-3 py-1 text-xs cursor-pointer ${
                      seedInput.trim()
                        ? 'border-brand bg-brand-soft text-brand font-medium'
                        : 'border-hairline bg-canvas text-secondary'
                    }`}
                  >
                    <DiceFive className="h-3.5 w-3.5" />
                    {isZh ? '摇一个固定种子' : 'Roll Fixed Seed'}
                  </button>
                </div>
                <input
                  type="number"
                  min={0}
                  value={seedInput}
                  onChange={(e) => setSeedInput(e.target.value)}
                  placeholder={isZh ? '留空表示随机' : 'Leave blank for random'}
                  className="h-8 w-full rounded-lg border border-hairline bg-canvas px-2.5 font-mono text-xs text-ink"
                />
              </div>
            )}

            {/* REFERENCE PICKER POPOVER */}
            {activePopover === 'refs' && (
              <div className="space-y-2.5">
                <div className="flex items-center justify-between">
                  <h4 className="text-xs font-semibold text-ink">
                    {isZh
                      ? `选择参考图 (${refFiles.length}/${maxRefImages})`
                      : `Reference Images (${refFiles.length}/${maxRefImages})`}
                  </h4>
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => fileInputRef.current?.click()}
                  >
                    <UploadSimple className="h-3.5 w-3.5" />
                    {isZh ? '上传本地图片' : 'Upload File'}
                  </Button>
                </div>
                <p className="text-[11px] text-muted">
                  {isZh
                    ? '也可直接把看片台里的作品拖到底部配方条，或点下方历史作品快速加入。'
                    : 'Or drag any gallery print directly onto the dock below.'}
                </p>
                {flatPrints.length > 0 && (
                  <div className="grid grid-cols-4 gap-1.5 max-h-48 overflow-y-auto">
                    {flatPrints.slice(0, 12).map((item) => (
                      <button
                        key={item.key}
                        type="button"
                        onClick={() => void handlePromotePrintAsReference(item.gen, item.asset)}
                        className="relative aspect-square rounded-lg overflow-hidden border border-hairline hover:border-brand cursor-pointer"
                      >
                        <AuthStudioImage
                          client={client}
                          url={item.asset.url}
                          alt={item.gen.prompt}
                          className="h-full w-full object-cover"
                        />
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* HELP / SHORTCUTS POPOVER */}
            {activePopover === 'help' && (
              <div className="space-y-2">
                <h4 className="text-xs font-semibold text-ink">
                  {isZh ? '暗房快捷键与手势' : 'Darkroom Shortcuts'}
                </h4>
                <div className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-xs">
                  <kbd className="rounded bg-subtle px-1.5 py-0.5 font-mono text-[11px]">/</kbd>
                  <span className="text-secondary">{isZh ? '聚焦提示词输入' : 'Focus prompt'}</span>
                  <kbd className="rounded bg-subtle px-1.5 py-0.5 font-mono text-[11px]">Ctrl/⌘ + Enter</kbd>
                  <span className="text-secondary">{isZh ? '立即冲洗生成' : 'Develop now'}</span>
                  <kbd className="rounded bg-subtle px-1.5 py-0.5 font-mono text-[11px]">E</kbd>
                  <span className="text-secondary">{isZh ? '打开算力引擎与定时开服抽屉' : 'Compute Engine drawer'}</span>
                  <kbd className="rounded bg-subtle px-1.5 py-0.5 font-mono text-[11px]">拖作品 → 配方条</kbd>
                  <span className="text-secondary">{isZh ? '直接设为 <Picture N> 参考图' : 'Attach as <Picture N>'}</span>
                  <kbd className="rounded bg-subtle px-1.5 py-0.5 font-mono text-[11px]">← → / C / R</kbd>
                  <span className="text-secondary">{isZh ? '放大镜切图 / A-B 分屏 / 复用配方' : 'Loupe nav / A-B split / Reuse'}</span>
                </div>
              </div>
            )}
          </div>
        )}

        {/* Hidden local file uploader */}
        <input
          ref={fileInputRef}
          type="file"
          multiple={maxRefImages > 1}
          accept="image/png,image/jpeg,image/webp"
          className="hidden"
          onChange={(e) => {
            const picked = Array.from(e.target.files ?? []);
            if (picked.length > 0) {
              setRefFiles((prev) => {
                const combined = maxRefImages > 1 ? [...prev, ...picked] : [picked[0]];
                return combined.slice(0, maxRefImages);
              });
              if (supportsInstructionEdit) setEditMode('edit');
            }
            e.target.value = '';
          }}
        />

        {/* Reference Strip (shown when refs attached or pending reuse hint) */}
        {(refFiles.length > 0 || pendingRefHint) && (
          <div className="mb-2.5 pb-2.5 border-b border-dashed border-border-strong flex flex-wrap items-center gap-2">
            {pendingRefHint && refFiles.length === 0 ? (
              <div className="flex w-full items-center justify-between gap-2 text-xs text-warn">
                <span>
                  {isZh
                    ? `已载入 ${pendingRefHint.mode} 配方，请拖入或上传参考底图`
                    : `Attach reference image(s) for ${pendingRefHint.mode}`}
                </span>
                <button
                  type="button"
                  onClick={() => setPendingRefHint(null)}
                  className="rounded-md px-2 py-0.5 text-[11px] bg-warn/15 hover:bg-warn/25 cursor-pointer"
                >
                  {isZh ? '改为文生图' : 'Switch to txt2img'}
                </button>
              </div>
            ) : (
              <>
                {refFiles.map((file, idx) => (
                  <div
                    key={`${file.name}-${idx}`}
                    className="group/slot relative h-12 w-12 rounded-lg overflow-hidden border border-border-strong bg-subtle shrink-0"
                  >
                    {refPreviewUrls[idx] && (
                      <img
                        src={refPreviewUrls[idx]}
                        alt={`Picture ${idx + 1}`}
                        className="h-full w-full object-cover"
                      />
                    )}
                    <button
                      type="button"
                      onClick={() => insertTokenIntoPrompt(`<Picture ${idx + 1}>`)}
                      title={isZh ? `点击插入 <Picture ${idx + 1}>` : `Insert <Picture ${idx + 1}>`}
                      className="absolute left-0.5 bottom-0.5 rounded bg-brand px-1 py-0.5 font-mono text-[9px] font-bold text-white cursor-pointer"
                    >
                      P{idx + 1}
                    </button>
                    <button
                      type="button"
                      onClick={() => setRefFiles((prev) => prev.filter((_, i) => i !== idx))}
                      aria-label={`Remove Picture ${idx + 1}`}
                      className="absolute right-0.5 top-0.5 hidden group-hover/slot:flex h-4 w-4 items-center justify-center rounded-full bg-black/70 text-white cursor-pointer"
                    >
                      <X className="h-2.5 w-2.5" />
                    </button>
                  </div>
                ))}
                {refFiles.length < maxRefImages && (
                  <button
                    type="button"
                    onClick={() => setActivePopover('refs')}
                    className="flex h-12 w-12 items-center justify-center rounded-lg border border-dashed border-border-strong text-muted hover:border-brand hover:text-brand cursor-pointer"
                    title={isZh ? '添加参考图' : 'Add reference'}
                  >
                    <Plus className="h-4 w-4" />
                  </button>
                )}
                {supportsInstructionEdit && supportsImg2Img && (
                  <div className="inline-flex rounded-lg border border-hairline bg-surface p-0.5 text-[11px] ml-1">
                    <button
                      type="button"
                      onClick={() => setEditMode('edit')}
                      className={`rounded-md px-2 py-0.5 cursor-pointer ${
                        editMode === 'edit' ? 'bg-brand text-white' : 'text-secondary'
                      }`}
                    >
                      {isZh ? '指令修图' : 'Edit'}
                    </button>
                    <button
                      type="button"
                      onClick={() => setEditMode('img2img')}
                      className={`rounded-md px-2 py-0.5 cursor-pointer ${
                        editMode === 'img2img' ? 'bg-brand text-white' : 'text-secondary'
                      }`}
                    >
                      img2img
                    </button>
                  </div>
                )}
                <button
                  type="button"
                  onClick={() => setRefFiles([])}
                  className="ml-auto text-[11px] text-muted hover:text-danger cursor-pointer"
                >
                  {isZh ? '清空参考' : 'Clear'}
                </button>
              </>
            )}
          </div>
        )}

        {/* Native Auto-Growing & Expandable Prompt Editor */}
        {(() => {
          const refBadges = promptTokens.filter((seg) => seg.kind !== 'plain');
          const showMetaBar = promptExpanded || prompt.length > 80 || refBadges.length > 0;
          return (
            <div className="space-y-1.5">
              {showMetaBar && (
                <div className="flex flex-wrap items-center justify-between gap-2 px-0.5 text-[11px] text-muted">
                  <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                    {promptExpanded && (
                      <span className="font-semibold text-ink">
                        {isZh ? '长提示词编辑器' : 'Prompt Composer'}
                      </span>
                    )}
                    {refBadges.map((seg, i) => (
                      <span
                        key={`${seg.text}-${i}`}
                        className={`rounded-md px-1.5 py-0.5 font-mono text-[10.5px] font-medium ${
                          seg.kind === 'ok'
                            ? 'bg-brand-soft text-brand border border-brand-border/70'
                            : 'bg-warn-soft text-warn border border-warn/40'
                        }`}
                        title={
                          seg.kind === 'bad'
                            ? isZh
                              ? '未挂载对应序号的参考图'
                              : 'No matching reference image attached'
                            : undefined
                        }
                      >
                        {seg.text}
                        {seg.kind === 'bad' ? (isZh ? ' (缺图)' : ' (missing)') : ''}
                      </span>
                    ))}
                  </div>
                  <div className="flex items-center gap-2 shrink-0 ml-auto">
                    <span className="font-mono tabular">
                      {prompt.length} {isZh ? '字' : 'chars'}
                    </span>
                    {prompt.length > 0 && (
                      <button
                        type="button"
                        onClick={() => {
                          setPrompt('');
                          promptRef.current?.focus();
                        }}
                        className="text-muted hover:text-danger cursor-pointer"
                      >
                        {isZh ? '清空' : 'Clear'}
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => {
                        setPromptExpanded((v) => !v);
                        window.setTimeout(() => promptRef.current?.focus(), 0);
                      }}
                      className="inline-flex items-center gap-1 rounded-md border border-hairline bg-surface px-2 py-0.5 text-secondary hover:border-brand hover:text-brand cursor-pointer"
                    >
                      {promptExpanded ? (
                        <>
                          <ArrowsInSimple className="h-3 w-3" />
                          <span>{isZh ? '收起' : 'Collapse'}</span>
                        </>
                      ) : (
                        <>
                          <ArrowsOutSimple className="h-3 w-3" />
                          <span>{isZh ? '展开大框' : 'Expand'}</span>
                        </>
                      )}
                    </button>
                  </div>
                </div>
              )}

              <div className="flex items-end gap-2">
                <textarea
                  ref={promptRef}
                  rows={promptExpanded ? 11 : 2}
                  value={prompt}
                  onChange={(e) => setPrompt(e.target.value)}
                  onKeyDown={(e) => {
                    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter' && canSubmitGeneration) {
                      e.preventDefault();
                      void handleGenerate();
                    }
                  }}
                  placeholder={
                    refFiles.length > 0 && supportsInstructionEdit && editMode === 'edit'
                      ? isZh
                        ? '描述修改指令，例如：把 <Picture 1> 的主体放进 <Picture 2> 的霓虹雨夜…'
                        : 'Describe edits referencing <Picture 1>, <Picture 2>...'
                      : isZh
                        ? '描述你想冲洗的画面… 拖任意作品进来即成为 <Picture 1> 参考（Ctrl+Enter 冲洗）'
                        : 'Describe your shot... Drag any print here for <Picture 1> (Ctrl+Enter)'
                  }
                  className={`flex-1 min-w-0 block w-full rounded-xl border border-hairline/75 bg-surface/65 px-3 py-2 text-sm leading-relaxed text-ink caret-brand placeholder:text-muted focus:border-brand/60 focus:bg-surface focus:outline-none overflow-y-auto selection:bg-brand-border/50 transition-colors ${
                    promptExpanded
                      ? 'min-h-[260px] max-h-[56vh] resize-y'
                      : 'resize-none max-h-[200px]'
                  }`}
                />

                {!showMetaBar && (
                  <button
                    type="button"
                    onClick={() => {
                      setPromptExpanded(true);
                      window.setTimeout(() => promptRef.current?.focus(), 0);
                    }}
                    title={isZh ? '展开大编辑器（适合编写长提示词）' : 'Expand prompt editor'}
                    aria-label={isZh ? '展开大编辑器' : 'Expand prompt editor'}
                    className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-hairline bg-surface text-muted hover:border-brand hover:text-brand cursor-pointer"
                  >
                    <ArrowsOutSimple className="h-4 w-4" />
                  </button>
                )}

                <Button
                  variant="primary"
                  size="md"
                  disabled={!canSubmitGeneration}
                  onClick={() => void handleGenerate()}
                  className="shrink-0 h-10 px-4 rounded-xl"
                >
                  {submittingTask ? (
                    <CircleNotch className="h-4 w-4 animate-spin" />
                  ) : (
                    <PaperPlaneTilt className="h-4 w-4" weight="fill" />
                  )}
                  <span>
                    {submittingTask
                      ? isZh
                        ? '入队中…'
                        : 'Queuing…'
                      : refFiles.length > 0
                        ? isZh
                          ? '修图冲洗'
                          : 'Edit'
                        : isZh
                          ? '冲洗'
                          : 'Develop'}
                  </span>
                </Button>
              </div>
            </div>
          );
        })()}

        {/* Natural-Language Interactive Recipe Sentence */}
        <div className="mt-2 flex flex-wrap items-center gap-1.5 text-xs text-muted leading-7">
          <span>{isZh ? '用' : 'With'}</span>
          <button
            type="button"
            onClick={() => setActivePopover((p) => (p === 'model' ? null : 'model'))}
            className={`inline-flex items-center gap-1 rounded-lg border px-2 py-0.5 font-medium transition-colors cursor-pointer ${
              activePopover === 'model'
                ? 'border-brand-border bg-brand-soft text-brand'
                : 'border-hairline bg-subtle text-ink hover:border-brand-border hover:text-brand'
            }`}
          >
            <span>{selectedPreset?.display_name || presetId}</span>
          </button>

          {supportsPromptExpand && (
            <button
              type="button"
              onClick={() => setExpandPrompt((v) => !v)}
              title={
                isZh
                  ? '官方 Qwen3.5-9B 自动扩写：开启后将简短中/英文提示词扩写为官方同款精细视觉脚本（首次需下载 6.8 GiB）'
                  : 'Official Qwen3.5-9B Prompt Expander (6.8 GiB): expands short prompts into detailed visual captions'
              }
              className={`inline-flex items-center gap-1 rounded-lg border px-2 py-0.5 font-medium transition-colors cursor-pointer ${
                expandPrompt
                  ? 'border-brand-border bg-brand-soft text-brand'
                  : 'border-dashed border-border-strong text-muted hover:border-brand hover:text-brand'
              }`}
            >
              <Sparkle className="h-3 w-3" weight={expandPrompt ? 'fill' : 'regular'} />
              <span>{expandPrompt ? (isZh ? '官方扩写 开' : 'PE On') : isZh ? '官方扩写 关' : 'PE Off'}</span>
            </button>
          )}

          <button
            type="button"
            onClick={() => setActivePopover((p) => (p === 'params' ? null : 'params'))}
            className={`inline-flex items-center gap-1 rounded-lg border px-2 py-0.5 font-mono text-[11.5px] transition-colors cursor-pointer ${
              activePopover === 'params'
                ? 'border-brand-border bg-brand-soft text-brand'
                : 'border-hairline bg-subtle text-ink hover:border-brand-border hover:text-brand'
            }`}
          >
            {effectiveSteps} {isZh ? '步' : 'st'}
          </button>

          <span>{isZh ? '出' : '×'}</span>
          <button
            type="button"
            onClick={() => setActivePopover((p) => (p === 'count' ? null : 'count'))}
            className={`inline-flex items-center rounded-lg border px-2 py-0.5 font-medium transition-colors cursor-pointer ${
              activePopover === 'count'
                ? 'border-brand-border bg-brand-soft text-brand'
                : 'border-hairline bg-subtle text-ink hover:border-brand-border hover:text-brand'
            }`}
          >
            {batchSize} {isZh ? '张' : 'img'}
          </button>

          <button
            type="button"
            onClick={() => setActivePopover((p) => (p === 'ratio' ? null : 'ratio'))}
            className={`inline-flex items-center rounded-lg border px-2 py-0.5 font-mono text-[11.5px] transition-colors cursor-pointer ${
              activePopover === 'ratio'
                ? 'border-brand-border bg-brand-soft text-brand'
                : 'border-hairline bg-subtle text-ink hover:border-brand-border hover:text-brand'
            }`}
          >
            {currentRatioLabel}
          </button>

          <span>{isZh ? '，叠' : ','}</span>
          <button
            type="button"
            onClick={() => setActivePopover((p) => (p === 'lora' ? null : 'lora'))}
            className={`inline-flex items-center gap-1 rounded-lg border px-2 py-0.5 transition-colors cursor-pointer ${
              selectedLoras.length > 0
                ? 'border-brand-border bg-brand-soft/70 text-brand font-medium'
                : 'border-dashed border-border-strong text-muted hover:border-brand hover:text-brand'
            }`}
          >
            {selectedLoras.length > 0
              ? `${selectedLoras.length} LoRA`
              : isZh
                ? '+ LoRA 风格'
                : '+ LoRA'}
          </button>

          <span>{isZh ? '，参考' : ','}</span>
          <button
            type="button"
            onClick={() => setActivePopover((p) => (p === 'refs' ? null : 'refs'))}
            className={`inline-flex items-center gap-1 rounded-lg border px-2 py-0.5 transition-colors cursor-pointer ${
              refFiles.length > 0
                ? 'border-brand-border bg-brand-soft/70 text-brand font-medium'
                : 'border-dashed border-border-strong text-muted hover:border-brand hover:text-brand'
            }`}
          >
            {refFiles.length > 0
              ? `${refFiles.length}/${maxRefImages} ${isZh ? '张图' : 'ref'}`
              : isZh
                ? '+ 参考图'
                : '+ Ref'}
          </button>

          <button
            type="button"
            onClick={() => setActivePopover((p) => (p === 'seed' ? null : 'seed'))}
            className={`inline-flex items-center rounded-lg border px-2 py-0.5 font-mono text-[11px] transition-colors cursor-pointer ${
              seedInput.trim()
                ? 'border-brand-border bg-brand-soft/70 text-brand'
                : 'border-hairline bg-subtle text-secondary hover:text-ink'
            }`}
          >
            {seedInput.trim() ? `#${seedInput.trim()}` : isZh ? '随机种子' : 'Random Seed'}
          </button>

          <span className="hidden sm:inline">{isZh ? '，在' : 'on'}</span>
          <button
            type="button"
            onClick={() => setComputeDrawerOpen(true)}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2 py-0.5 font-medium transition-colors cursor-pointer ${
              isSelectedPresetIncompatible
                ? 'border-warn/50 bg-warn-soft text-warn'
                : 'border-hairline bg-subtle text-ink hover:border-brand-border hover:text-brand'
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                isWarm ? 'bg-ok' : isHuntingOrWarming ? 'bg-brand' : 'bg-muted'
              }`}
            />
            <span>
              {!runtime?.configured
                ? isZh
                  ? '未配置算力'
                  : 'No Engine'
                : isWarm
                  ? activeGpuLabel
                  : isHuntingOrWarming
                    ? isZh
                      ? '蹲卡中'
                      : 'Hunting'
                    : isZh
                      ? '休眠(自动唤醒)'
                      : 'Sleep(Auto-wake)'}
            </span>
          </button>
        </div>

        {/* Non-Blocking Contextual Notices */}
        {!runtime?.configured && (
          <div className="mt-2 flex items-center justify-between gap-2 rounded-xl border border-brand-border/60 bg-brand-soft/50 px-3 py-1.5 text-xs text-ink">
            <span>
              {isZh
                ? '尚未初始化算力引擎：选择算力账号与抢卡阶梯后即可随时开图（关机 0 CU）。'
                : 'Initialize your Compute Engine once to start developing on demand (0 CU when idle).'}
            </span>
            <Button variant="primary" size="sm" onClick={() => setComputeDrawerOpen(true)}>
              <SlidersHorizontal className="h-3.5 w-3.5" />
              {isZh ? '配置算力' : 'Setup'}
            </Button>
          </div>
        )}

        {isSelectedPresetIncompatible && (
          <div className="mt-2 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-warn/40 bg-warn-soft px-3 py-1.5 text-xs text-warn">
            <span className="flex items-center gap-1.5">
              <WarningCircle className="h-4 w-4 shrink-0" />
              {isZh
                ? `当前热卡 (${activeGpuLabel}) 无法运行 ${selectedPreset?.display_name}，可一键切用 Anima/SDXL 或调整抢卡阶梯。`
                : `${selectedPreset?.display_name} cannot run on ${activeGpuLabel}. Switch to Anima or upgrade GPU ladder.`}
            </span>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => setPresetId('wai-anima')}
                className="rounded-lg border border-warn/40 bg-surface px-2 py-0.5 text-[11px] font-medium text-ink hover:border-warn cursor-pointer"
              >
                {isZh ? '切到 WAI-ANIMA' : 'Use Anima'}
              </button>
              <button
                type="button"
                onClick={() => setComputeDrawerOpen(true)}
                className="rounded-lg bg-warn px-2 py-0.5 text-[11px] font-medium text-white cursor-pointer"
              >
                {isZh ? '调整抢卡阶梯' : 'Adjust Ladder'}
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Decoupled Compute Engine & Scheduled Wake Drawer */}
      <StudioComputeDrawer
        open={computeDrawerOpen}
        onClose={() => setComputeDrawerOpen(false)}
        client={client}
        locale={locale}
        canManageEndpoints={canManageEndpoints}
        accounts={accounts}
        providers={providers}
        models={presets}
        runtime={runtime}
        onNotify={onNotify}
        onSaved={async () => {
          await Promise.all([
            queryClient.invalidateQueries({ queryKey: ['media-studio-runtime'] }),
            queryClient.invalidateQueries({ queryKey: ['media-studio-models'] }),
            onRefresh(),
          ]);
        }}
      />

      {canManageEndpoints && (
        <StudioExternalApiModal
          open={externalApiModalOpen}
          onClose={() => setExternalApiModalOpen(false)}
          client={client}
          locale={locale}
          models={presets}
          loras={allLoras}
          onNotify={onNotify}
        />
      )}

      {/* ============================================================
          Fullscreen「放大镜」Loupe Inspector with A/B Split Compare
         ============================================================ */}
      {loupeItem && (
        <div
          ref={loupeRef}
          role="dialog"
          aria-modal="true"
          aria-label={isZh ? '暗房放大镜检视' : 'Darkroom Loupe Inspector'}
          className="fixed inset-0 z-50 grid grid-cols-1 lg:grid-cols-[1fr_340px] grid-rows-[52px_1fr_84px] bg-canvas/98 backdrop-blur-md"
        >
          {/* Loupe Top Bar */}
          <div className="lg:col-span-2 flex items-center justify-between gap-3 px-4 border-b border-hairline">
            <div className="flex items-center gap-2 min-w-0">
              <ImageIcon className="h-4 w-4 text-brand shrink-0" />
              <span className="font-mono text-xs font-semibold text-ink truncate">
                {loupeItem.gen.preset_id} · #{loupeItem.asset.seed}
              </span>
              {compareB && (
                <Badge tone="brand">
                  {isZh ? `A/B 对比 #${compareB.asset.seed}` : `A/B vs #${compareB.asset.seed}`}
                </Badge>
              )}
            </div>
            <div className="flex items-center gap-2">
              {flatPrints.length > 1 && (
                <button
                  type="button"
                  onClick={() => {
                    if (compareB) setCompareB(null);
                    else {
                      const other = flatPrints.find((p) => p.key !== loupeItem.key) ?? null;
                      if (other) {
                        setCompareB(other);
                        setSplitPct(50);
                      }
                    }
                  }}
                  className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium cursor-pointer ${
                    compareB
                      ? 'border-brand bg-brand text-white'
                      : 'border-hairline bg-surface text-secondary hover:text-ink'
                  }`}
                >
                  <Columns className="h-3.5 w-3.5" />
                  {isZh ? 'A/B 分屏 (C)' : 'A/B Split (C)'}
                </button>
              )}
              <button
                type="button"
                onClick={() => {
                  setLoupeItem(null);
                  setCompareB(null);
                }}
                aria-label={isZh ? '关闭放大镜' : 'Close loupe'}
                className="rounded-lg p-1.5 text-muted hover:bg-subtle hover:text-ink cursor-pointer"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
          </div>

          {/* Loupe Main Stage (Single or Draggable A/B Split) */}
          <div className="relative flex items-center justify-center p-4 overflow-hidden select-none">
            <div
              ref={splitFrameRef}
              onPointerMove={(e) => {
                if (compareB && e.buttons === 1) handleSplitPointerMove(e.clientX);
              }}
              onPointerDown={(e) => {
                if (compareB) handleSplitPointerMove(e.clientX);
              }}
              className="relative max-h-full max-w-full rounded-xl overflow-hidden shadow-2xl border border-hairline bg-black"
            >
              {/* Base Image (B when comparing, or current image) */}
              <AuthStudioImage
                client={client}
                url={compareB ? compareB.asset.url : loupeItem.asset.url}
                alt={compareB ? compareB.gen.prompt : loupeItem.gen.prompt}
                eager
                className="max-h-[calc(100vh-180px)] w-auto object-contain block"
              />

              {/* Split Overlay Image A */}
              {compareB && (
                <>
                  <div
                    className="absolute inset-0 overflow-hidden"
                    style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
                  >
                    <AuthStudioImage
                      client={client}
                      url={loupeItem.asset.url}
                      alt={loupeItem.gen.prompt}
                      eager
                      className="h-full w-full object-contain block"
                    />
                  </div>
                  <div
                    className="absolute top-0 bottom-0 w-0.5 bg-white shadow-lg cursor-ew-resize"
                    style={{ left: `${splitPct}%` }}
                  >
                    <span className="absolute top-1/2 -left-4 -translate-y-1/2 flex h-8 w-8 items-center justify-center rounded-full bg-white text-black text-xs font-bold shadow-md">
                      ⇄
                    </span>
                  </div>
                  <span className="absolute left-3 top-3 rounded-full bg-black/65 px-2.5 py-0.5 font-mono text-[11px] text-white">
                    A · #{loupeItem.asset.seed}
                  </span>
                  <span className="absolute right-3 top-3 rounded-full bg-black/65 px-2.5 py-0.5 font-mono text-[11px] text-white">
                    B · #{compareB.asset.seed}
                  </span>
                </>
              )}
            </div>
          </div>

          {/* Right Recipe Card */}
          <div className="hidden lg:flex lg:row-span-2 flex-col justify-between border-l border-hairline bg-surface p-4 overflow-y-auto space-y-4">
            <div className="space-y-3.5">
              <div className="flex flex-wrap items-center gap-1.5">
                <Badge tone="brand">{loupeItem.gen.preset_id}</Badge>
                <Badge tone="neutral">{loupeItem.gen.mode}</Badge>
                {loupeItem.gen.active_accelerator && (
                  <Badge tone="ok">{loupeItem.gen.active_accelerator}</Badge>
                )}
              </div>

              <div className="space-y-1">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-muted">
                  Prompt
                </div>
                <p className="rounded-xl border border-hairline bg-canvas p-2.5 text-xs text-ink leading-relaxed whitespace-pre-wrap">
                  {loupeItem.gen.prompt}
                </p>
              </div>

              {loupeItem.gen.negative_prompt && (
                <div className="space-y-1">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-muted">
                    Negative
                  </div>
                  <p className="rounded-xl border border-hairline bg-canvas p-2.5 text-xs text-secondary">
                    {loupeItem.gen.negative_prompt}
                  </p>
                </div>
              )}

              {loupeItem.gen.loras && loupeItem.gen.loras.length > 0 && (
                <div className="space-y-1">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-muted">
                    LoRAs
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {loupeItem.gen.loras.map((l) => (
                      <Badge key={l.lora_id} tone="neutral">
                        {l.display_name || l.lora_id} ({l.strength})
                      </Badge>
                    ))}
                  </div>
                </div>
              )}

              <dl className="grid grid-cols-2 gap-y-1.5 text-xs font-mono">
                <dt className="text-muted">Seed</dt>
                <dd className="text-right text-ink">{loupeItem.asset.seed}</dd>
                <dt className="text-muted">Size</dt>
                <dd className="text-right text-ink">
                  {loupeItem.asset.width}×{loupeItem.asset.height}
                </dd>
                <dt className="text-muted">Steps</dt>
                <dd className="text-right text-ink">{loupeItem.gen.steps}</dd>
                <dt className="text-muted">CFG</dt>
                <dd className="text-right text-ink">{loupeItem.gen.cfg}</dd>
              </dl>
            </div>

            <div className="grid grid-cols-2 gap-2 pt-3 border-t border-hairline">
              <Button
                variant="primary"
                size="sm"
                className="col-span-2"
                onClick={() => handleReuseSettings(loupeItem.gen, loupeItem.asset)}
              >
                <ArrowCounterClockwise className="h-3.5 w-3.5" />
                {isZh ? '复刻配方 (R)' : 'Reuse Recipe (R)'}
              </Button>
              <Button
                variant="secondary"
                size="sm"
                onClick={() => void handlePromotePrintAsReference(loupeItem.gen, loupeItem.asset)}
              >
                <UploadSimple className="h-3.5 w-3.5" />
                {isZh ? '设为参考' : 'Use Ref'}
              </Button>
              <Button
                variant="secondary"
                size="sm"
                onClick={() => void handleDownloadAsset(loupeItem.gen, loupeItem.asset)}
              >
                <DownloadSimple className="h-3.5 w-3.5" />
                {isZh ? '下载' : 'Download'}
              </Button>
              <Button
                variant="danger"
                size="sm"
                className="col-span-2"
                onClick={() => setPendingDeleteGen(loupeItem.gen)}
              >
                <Trash className="h-3.5 w-3.5" />
                {loupeItem.gen.images.length > 1
                  ? isZh
                    ? `删除整批 (${loupeItem.gen.images.length} 张)`
                    : `Delete Batch (${loupeItem.gen.images.length})`
                  : isZh
                    ? '永久删除'
                    : 'Delete'}
              </Button>
            </div>
          </div>

          {/* Bottom Filmstrip */}
          <div className="flex items-center gap-2 px-4 overflow-x-auto border-t border-hairline bg-surface/80">
            {flatPrints.map((item) => {
              const isA = item.key === loupeItem.key;
              const isB = compareB?.key === item.key;
              return (
                <button
                  key={item.key}
                  type="button"
                  onClick={() => {
                    if (compareB && !isA) setCompareB(item);
                    else setLoupeItem(item);
                  }}
                  className={`relative h-14 w-14 shrink-0 rounded-md overflow-hidden transition-opacity cursor-pointer ${
                    isA
                      ? 'ring-2 ring-brand opacity-100'
                      : isB
                        ? 'ring-2 ring-ok opacity-100'
                        : 'opacity-55 hover:opacity-95'
                  }`}
                >
                  <AuthStudioImage
                    client={client}
                    url={item.asset.url}
                    alt={item.gen.prompt}
                    className="h-full w-full object-cover"
                  />
                </button>
              );
            })}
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
            aria-label={isZh ? '确认删除作品' : 'Confirm deletion'}
            className="max-w-md w-full rounded-2xl border border-hairline bg-surface p-5 space-y-4"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-ink">
                {pendingDeleteGen.images.length > 1
                  ? isZh
                    ? `确认删除整批 ${pendingDeleteGen.images.length} 张作品？`
                    : `Delete entire batch of ${pendingDeleteGen.images.length} prints?`
                  : isZh
                    ? '确认永久删除这张作品？'
                    : 'Delete this print permanently?'}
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
                  ? `该批次包含 ${pendingDeleteGen.images.length} 张同次生成的原图，删除后会一并永久移除，无法撤销。`
                  : `This removes all ${pendingDeleteGen.images.length} images in this batch permanently.`
                : isZh
                  ? '删除后将永久移除看片台记录与对象存储中的原图文件，无法撤销。'
                  : 'This permanently deletes the image and its gallery metadata.'}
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
                {deletingGen ? (
                  <CircleNotch className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Trash className="h-3.5 w-3.5" />
                )}
                {isZh ? '确认删除' : 'Delete'}
              </Button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

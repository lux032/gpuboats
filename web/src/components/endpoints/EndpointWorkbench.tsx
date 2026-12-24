import {
  ArrowRight,
  CaretDown,
  Clock,
  Info,
  Lightning,
  MagnifyingGlass,
  PencilSimple,
  Play,
  ShieldWarning,
  SlidersHorizontal,
  Sparkle,
  WarningCircle,
} from '@phosphor-icons/react';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import type {
  AcceleratorPreflightItem,
  AcceleratorTierSpec,
  AccountRecord,
  ApiClient,
  EndpointPreflightResponse,
  KvCacheType,
  LlamaCppEngineConfig,
  ModelEndpointRecord,
  ProviderInfo,
  StudioScheduleBehavior,
  StudioScheduleConfig,
  StudioScheduleRepeat,
  StudioScheduleTimezone,
  T4RecommendationProfile,
} from '../../lib/api';
import {
  buildDynamicDailyCuPresets,
  formatAccountBalance,
  formatLadderCoverageForCu,
  getLadderRateRange,
  isValidHfModelId,
  providerSupportsEndpoints,
  resolveBillingUnit,
  sanitizeHfModelInput,
} from '../../lib/billing';
import {
  formatEngineLabel,
  formatT4StrategyTier,
  formatVerificationStatus,
  type Locale,
} from '../../lib/i18n';
import { ENDPOINT_HUNTING_TEMPLATES, HuntingLadderEditor } from '../HuntingLadderEditor';
import { ModelBrandLogo, resolveLogoKeyForModelId } from '../ModelBrandLogo';
import type { EndpointPrefill } from '../QuickStartView';
import { Badge, Button, Card } from '../ui/primitives';
import {
  ALL_ENDPOINT_PRESETS,
  QUICK_SCENARIO_CHIPS,
  SCHEDULE_TZ_OPTIONS,
  SLEEP_SENTINEL_ALWAYS_ON,
  UNIFIED_IDLE_SLEEP_OPTIONS,
  WORKBENCH_PROTOCOL_OPTIONS,
  defaultTomorrowDate,
  formatLiveClockInTz,
  formatShortFileName,
  isOnceScheduleInFuture,
  makeUniqueSlug,
  parseKvCacheType,
  pickDefaultLadderFromMatrix,
  protocolPath,
  sanitizeSlug,
  sleepOptionToLifecycle,
  verificationTone,
  type CapabilityKind,
  type EndpointPresetItem,
  type EngineKind,
} from './endpointHelpers';

export interface EndpointWorkbenchProps {
  client: ApiClient;
  locale: Locale;
  hasAdminScope: boolean;
  active?: boolean;
  accounts: AccountRecord[];
  providers: ProviderInfo[];
  endpoints: ModelEndpointRecord[];
  prefill?: EndpointPrefill | null;
  onConsumePrefill?: () => void;
  selectedPreset?: EndpointPresetItem | null;
  onConsumeSelectedPreset?: () => void;
  onOpenPresetModal: () => void;
  onNotify: (tone: 'ok' | 'danger', msg: string) => void;
  onCreated: (created: ModelEndpointRecord, autoWake: boolean) => Promise<void>;
}

export const EndpointWorkbench: React.FC<EndpointWorkbenchProps> = ({
  client,
  locale,
  hasAdminScope,
  active = true,
  accounts,
  providers,
  endpoints,
  prefill,
  onConsumePrefill,
  selectedPreset,
  onConsumeSelectedPreset,
  onOpenPresetModal,
  onNotify,
  onCreated,
}) => {
  const isZh = locale === 'zh';

  // Section 1: Model, Protocol & Identity
  const [epId, setEpId] = useState(() => makeUniqueSlug('ep-hy-mt3-1-8b', endpoints));
  const [epName, setEpName] = useState('Hy-MT3-1.8B');
  const [capability, setCapability] = useState<'llm' | 'embedding' | 'rerank'>('llm');
  const [engine, setEngine] = useState<EngineKind>('auto');
  const [modelName, setModelName] = useState('tencent/Hy-MT3-1.8B');
  const [cleanedUrlNotice, setCleanedUrlNotice] = useState<string | null>(null);
  const [quantization, setQuantization] = useState('fp16');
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
  const [activeRecTier, setActiveRecTier] = useState<string | null>(null);

  // Section 3: Account & First-Class GPU Hunting Ladder
  const eligibleAccounts = useMemo(
    () => accounts.filter((a) => providerSupportsEndpoints(a.provider, providers)),
    [accounts, providers]
  );
  const [accountId, setAccountId] = useState('');
  const activeAcc = useMemo(() => {
    if (accountId && eligibleAccounts.some((a) => a.id === accountId)) {
      return accountId;
    }
    const activeColab = eligibleAccounts.find((a) => a.status === 'active' && a.provider === 'colab');
    const firstActive = eligibleAccounts.find((a) => a.status === 'active');
    return activeColab?.id ?? firstActive?.id ?? eligibleAccounts[0]?.id ?? '';
  }, [accountId, eligibleAccounts]);

  const activeAccRecord = useMemo(
    () => eligibleAccounts.find((a) => a.id === activeAcc) ?? null,
    [eligibleAccounts, activeAcc]
  );
  const activeProvider = useMemo(
    () => (activeAccRecord ? providers.find((p) => p.name === activeAccRecord.provider) ?? null : null),
    [activeAccRecord, providers]
  );
  const providerGpuList = useMemo(() => {
    const raw = activeProvider?.accelerators?.length
      ? activeProvider.accelerators
      : ['G4', 'H100', 'A100', 'L4', 'T4'];
    const gpus = Array.from(new Set(raw.map((g) => g.toUpperCase()).filter((g) => g !== 'CPU')));
    return gpus.length > 0 ? gpus : ['L4', 'T4'];
  }, [activeProvider]);
  const activeSupportsHighMem = Boolean(
    activeProvider?.supports_high_mem || activeAccRecord?.provider === 'colab'
  );
  const activeBillingUnit = activeAccRecord
    ? resolveBillingUnit(activeAccRecord, providers)
    : 'CU';

  const [fallbackTiers, setFallbackTiers] = useState<AcceleratorTierSpec[]>([
    { accelerator: 'L4', high_mem: false },
    { accelerator: 'T4', high_mem: false },
  ]);
  const [huntEnabled, setHuntEnabled] = useState(true);
  const [huntMaxSeconds, setHuntMaxSeconds] = useState(3600);
  const [interTierCooldownSeconds, setInterTierCooldownSeconds] = useState(15);
  const [roundBackoffSeconds, setRoundBackoffSeconds] = useState<number[]>([90, 180, 300, 600]);

  // Section 4: Unified Idle Sleep, Dynamic Daily CU Guardrail & Schedule
  const [sleepSeconds, setSleepSeconds] = useState<number>(1800);
  const [maxDailyCu, setMaxDailyCu] = useState<number>(25);
  const [schedEnabled, setSchedEnabled] = useState(false);
  const [schedTz, setSchedTz] = useState<StudioScheduleTimezone>('Asia/Singapore');
  const [schedRepeat, setSchedRepeat] = useState<StudioScheduleRepeat>('daily');
  const [schedTime, setSchedTime] = useState('07:30');
  const [schedDate, setSchedDate] = useState(() => defaultTomorrowDate('Asia/Singapore'));
  const [schedBehavior, setSchedBehavior] = useState<StudioScheduleBehavior>('hunt');
  const [liveClock, setLiveClock] = useState(() => formatLiveClockInTz('Asia/Singapore'));
  const userPickedSchedDateRef = useRef(false);

  // Section 5: Collapsible Advanced Engine Config
  const [advancedOpen, setAdvancedOpen] = useState(false);

  // Submission & preflight states
  const [creatingMode, setCreatingMode] = useState<'create_only' | 'create_and_wake' | null>(null);
  const [preflight, setPreflight] = useState<EndpointPreflightResponse | null>(null);
  const [preflightLoading, setPreflightLoading] = useState(false);
  const [preflightErr, setPreflightErr] = useState<string | null>(null);

  // User-touch tracking refs
  const userEditedNameRef = useRef(false);
  const userEditedSlugRef = useRef(false);
  const userPickedQuantRef = useRef(false);
  const userPickedMaxLenRef = useRef(false);
  const userPickedFileRef = useRef(false);
  const llamaParamsTouchedRef = useRef(false);
  const userTouchedLadderRef = useRef(false);
  const userTouchedCuRef = useRef(false);
  const lastAutoLadderKeyRef = useRef<string>('');
  const preflightSeqRef = useRef(0);

  const primaryGpu = useMemo(
    () => fallbackTiers[0]?.accelerator.toUpperCase() || providerGpuList[0] || 'L4',
    [fallbackTiers, providerGpuList]
  );

  // Keep ladder tiers valid when switching compute account/provider
  useEffect(() => {
    setFallbackTiers((prev) => {
      const kept = prev
        .filter((t) => providerGpuList.includes(t.accelerator.toUpperCase()))
        .map((t) => ({
          accelerator: t.accelerator.toUpperCase(),
          high_mem: activeSupportsHighMem ? t.high_mem : false,
        }));
      if (kept.length > 0) return kept;
      return providerGpuList.slice(0, 2).map((g) => ({
        accelerator: g,
        high_mem: activeSupportsHighMem && ['G4', 'H100'].includes(g),
      }));
    });
  }, [providerGpuList, activeSupportsHighMem]);

  // Live timezone clock when schedule enabled and workbench is visible
  useEffect(() => {
    if (!active || !schedEnabled) return;
    setLiveClock(formatLiveClockInTz(schedTz));
    const timer = window.setInterval(() => setLiveClock(formatLiveClockInTz(schedTz)), 1000);
    return () => window.clearInterval(timer);
  }, [active, schedEnabled, schedTz]);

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
    setActiveRecTier(null);
    userPickedFileRef.current = false;
    llamaParamsTouchedRef.current = false;
  };

  const applyPreset = (p: EndpointPresetItem) => {
    const cap: 'llm' | 'embedding' | 'rerank' =
      p.capability === 'embedding' || p.capability === 'rerank' ? p.capability : 'llm';
    const nextSlug = makeUniqueSlug(p.id, endpoints);
    setEpId(nextSlug);
    setEpName(p.name);
    setCapability(cap);
    setEngine(p.engine);
    setModelName(p.model_name);
    setCleanedUrlNotice(null);
    setQuantization(p.quantization);
    setMaxModelLen(p.max_model_len);
    setSleepSeconds(p.idle_ttl_seconds);
    setMaxDailyCu(p.max_daily_cu);
    userEditedNameRef.current = false;
    userEditedSlugRef.current = false;
    userPickedQuantRef.current = false;
    userPickedMaxLenRef.current = false;
    userTouchedLadderRef.current = false;
    userTouchedCuRef.current = false;
    lastAutoLadderKeyRef.current = '';
    resetLlamaFormState();

    // Build sensible preset ladder aligned with provider capabilities
    const desired = p.t4Fit ? ['L4', 'T4'] : [p.accelerator, 'A100', 'L4'];
    const matched = Array.from(new Set(desired))
      .filter((g) => providerGpuList.includes(g))
      .map((g) => ({
        accelerator: g,
        high_mem: activeSupportsHighMem && ['G4', 'H100'].includes(g),
      }));
    if (matched.length > 0) {
      setFallbackTiers(matched);
    }
  };

  // Handle preset selection from parent modal
  useEffect(() => {
    if (!selectedPreset) return;
    applyPreset(selectedPreset);
    onConsumeSelectedPreset?.();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedPreset]);

  // Handle incoming prefill from QuickStart
  useEffect(() => {
    if (!prefill) return;
    const cap: 'llm' | 'embedding' | 'rerank' =
      prefill.capability === 'embedding' || prefill.capability === 'rerank'
        ? prefill.capability
        : 'llm';
    const sanitizedModel = sanitizeHfModelInput(prefill.model_name);
    const tail = sanitizedModel.includes('/') ? sanitizedModel.split('/').pop() : sanitizedModel;
    const nextSlug = makeUniqueSlug(prefill.id || (tail ? `ep-${tail}` : 'ep-model'), endpoints);
    setEpId(nextSlug);
    setEpName(prefill.name || tail || nextSlug);
    setCapability(cap);
    setEngine(prefill.engine ?? 'auto');
    setModelName(sanitizedModel);
    setCleanedUrlNotice(
      sanitizedModel !== prefill.model_name.trim() && isValidHfModelId(sanitizedModel)
        ? sanitizedModel
        : null
    );
    setQuantization(prefill.quantization);
    const acc = prefill.accelerator.toUpperCase();
    if (providerGpuList.includes(acc)) {
      setFallbackTiers([
        {
          accelerator: acc,
          high_mem: activeSupportsHighMem && ['G4', 'H100'].includes(acc),
        },
      ]);
      userTouchedLadderRef.current = true;
    } else {
      userTouchedLadderRef.current = false;
    }
    setSleepSeconds(prefill.idle_ttl_seconds);
    setMaxDailyCu(prefill.max_daily_cu);
    setMaxModelLen(null);
    userEditedNameRef.current = false;
    userEditedSlugRef.current = false;
    userPickedQuantRef.current = false;
    userPickedMaxLenRef.current = false;
    userTouchedCuRef.current = false;
    lastAutoLadderKeyRef.current = '';
    resetLlamaFormState();
    onConsumePrefill?.();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [prefill]);

  const matchedPreset = useMemo(
    () => ALL_ENDPOINT_PRESETS.find((p) => p.model_name === modelName.trim()) ?? null,
    [modelName]
  );

  const modelIdValid = useMemo(() => isValidHfModelId(modelName), [modelName]);
  const modelIdTouchedAndInvalid = modelName.trim().length > 0 && !modelIdValid;

  const cleanSlug = useMemo(() => sanitizeSlug(epId), [epId]);
  const slugAlreadyExists = useMemo(
    () => Boolean(cleanSlug) && endpoints.some((e) => e.id === cleanSlug),
    [endpoints, cleanSlug]
  );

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

  const ladderSignature = useMemo(
    () => fallbackTiers.map((t) => `${t.accelerator.toUpperCase()}:${t.high_mem ? '1' : '0'}`).join(','),
    [fallbackTiers]
  );

  // Invalidate risk consent whenever deployment inputs OR selected ladder change
  useEffect(() => {
    setAllowRiskyDeploy(false);
  }, [
    modelName,
    modelFile,
    modelRevision,
    capability,
    primaryGpu,
    ladderSignature,
    quantization,
    engine,
    maxModelLen,
    llamaCppConfig,
  ]);

  // Single-probe multi-GPU preflight
  const candidateAccKey = providerGpuList.join(',');
  useEffect(() => {
    const seq = ++preflightSeqRef.current;
    setPreflight(null);
    setPreflightErr(null);

    const trimmed = modelName.trim();
    if (!isValidHfModelId(trimmed)) {
      setPreflightLoading(false);
      return;
    }

    setPreflightLoading(true);
    const shouldSendLlamaCfg =
      engine === 'llamacpp' || Boolean(modelFile) || llamaParamsTouchedRef.current;
    const candidates = candidateAccKey ? candidateAccKey.split(',') : [primaryGpu];

    const timer = window.setTimeout(() => {
      void client
        .preflightEndpoint({
          model_name: trimmed,
          model_file: modelFile,
          model_revision: modelRevision.trim() || null,
          capability,
          accelerator: primaryGpu,
          candidate_accelerators: candidates,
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

          // Auto-populate untouched quant / max_model_len recommendations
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

          // Auto-select compatible hunting ladder when compatibility inputs change and user hasn't edited ladder
          const autoKey = [
            trimmed,
            modelFile ?? res.recommended_model_file ?? '',
            capability,
            engine,
            quantization,
            String(maxModelLen ?? ''),
            candidateAccKey,
          ].join('|');
          if (
            !userTouchedLadderRef.current &&
            res.accelerator_matrix &&
            res.accelerator_matrix.length > 0 &&
            lastAutoLadderKeyRef.current !== autoKey
          ) {
            const autoTiers = pickDefaultLadderFromMatrix(
              res.accelerator_matrix,
              candidates,
              activeSupportsHighMem
            );
            if (autoTiers.length > 0) {
              lastAutoLadderKeyRef.current = autoKey;
              setFallbackTiers(autoTiers);
              // Also ensure daily CU guardrail isn't absurdly tiny for the auto-selected tier
              if (!userTouchedCuRef.current && activeBillingUnit === 'CU') {
                const matRates: Record<string, number | null> = {};
                for (const m of res.accelerator_matrix) {
                  matRates[m.accelerator.toUpperCase()] = m.cu_per_hour;
                }
                const autoRange = getLadderRateRange(
                  autoTiers.map((t) => t.accelerator),
                  matRates
                );
                if (autoRange && autoRange.complete && maxDailyCu < autoRange.primaryRate * 2) {
                  const presets = buildDynamicDailyCuPresets(
                    autoTiers.map((t) => t.accelerator),
                    locale,
                    matRates
                  );
                  const sixHr = presets[1]?.value ?? presets[0]?.value;
                  if (sixHr) setMaxDailyCu(sixHr);
                }
              }
            }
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
    }, 420);

    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    client,
    modelName,
    modelFile,
    modelRevision,
    capability,
    primaryGpu,
    candidateAccKey,
    quantization,
    engine,
    maxModelLen,
    llamaCppConfig,
    matchedPreset,
    activeSupportsHighMem,
  ]);

  // Build GPU compatibility map from single-probe accelerator_matrix
  const tierCompatibilityMap = useMemo(() => {
    const map: Record<string, AcceleratorPreflightItem> = {};
    for (const item of preflight?.accelerator_matrix ?? []) {
      map[item.accelerator.toUpperCase()] = item;
    }
    return map;
  }, [preflight?.accelerator_matrix]);

  const incompatibleTiersInLadder = useMemo(
    () =>
      fallbackTiers.filter(
        (t) => tierCompatibilityMap[t.accelerator.toUpperCase()]?.status === 'incompatible'
      ),
    [fallbackTiers, tierCompatibilityMap]
  );

  const riskyTiersInLadder = useMemo(() => {
    const seen = new Set<string>();
    const out: AcceleratorPreflightItem[] = [];
    for (const t of fallbackTiers) {
      const acc = t.accelerator.toUpperCase();
      if (seen.has(acc)) continue;
      const item = tierCompatibilityMap[acc];
      if (item && item.status === 'risky') {
        seen.add(acc);
        out.push(item);
      }
    }
    return out;
  }, [fallbackTiers, tierCompatibilityMap]);

  const requiresRiskyConsent = Boolean(
    (preflight?.risks?.length ?? 0) > 0 || riskyTiersInLadder.length > 0
  );

  const matrixRateOverrides = useMemo(() => {
    const out: Record<string, number | null> = {};
    for (const item of preflight?.accelerator_matrix ?? []) {
      out[item.accelerator.toUpperCase()] = item.cu_per_hour;
    }
    return out;
  }, [preflight?.accelerator_matrix]);

  const clampedTiersInLadder = useMemo(
    () =>
      fallbackTiers
        .map((t) => tierCompatibilityMap[t.accelerator.toUpperCase()])
        .filter(
          (item): item is AcceleratorPreflightItem =>
            Boolean(item && item.primary_issue_code === 'CONTEXT_ADAPTIVE_CLAMP')
        ),
    [fallbackTiers, tierCompatibilityMap]
  );

  const ladderGpus = useMemo(
    () => fallbackTiers.map((t) => t.accelerator.toUpperCase()),
    [fallbackTiers]
  );
  const ladderRateRange = useMemo(
    () => getLadderRateRange(ladderGpus, matrixRateOverrides),
    [ladderGpus, matrixRateOverrides]
  );
  const dynamicCuChips = useMemo(
    () =>
      activeBillingUnit === 'CU'
        ? buildDynamicDailyCuPresets(ladderGpus, locale, matrixRateOverrides)
        : [],
    [activeBillingUnit, ladderGpus, locale, matrixRateOverrides]
  );
  const coverageText = useMemo(
    () =>
      activeBillingUnit === 'CU'
        ? formatLadderCoverageForCu(maxDailyCu, ladderGpus, locale, matrixRateOverrides)
        : isZh
          ? `当前平台按 ${activeBillingUnit} 计费，上限作为安全熔断参考值。`
          : `Platform bills in ${activeBillingUnit}; cap serves as an estimated safety guardrail.`,
    [activeBillingUnit, maxDailyCu, ladderGpus, locale, matrixRateOverrides, isZh]
  );
  const isLowBudgetWarn = Boolean(
    activeBillingUnit === 'CU' &&
      ladderRateRange &&
      ladderRateRange.complete &&
      Number.isFinite(maxDailyCu) &&
      maxDailyCu < ladderRateRange.maxRate
  );
  const isAlwaysOnShortBudgetWarn = Boolean(
    activeBillingUnit === 'CU' &&
      sleepSeconds === SLEEP_SENTINEL_ALWAYS_ON &&
      ladderRateRange &&
      ladderRateRange.complete &&
      Number.isFinite(maxDailyCu) &&
      maxDailyCu < ladderRateRange.primaryRate * 24 &&
      !isLowBudgetWarn
  );

  const targetRecs = useMemo<T4RecommendationProfile[]>(() => {
    if (preflight?.target_recommendations && preflight.target_recommendations.length > 0) {
      return preflight.target_recommendations;
    }
    return preflight?.t4_recommendations ?? [];
  }, [preflight]);

  const applyModelIdChange = (rawVal: string, autoClean: boolean) => {
    const nextVal = autoClean ? sanitizeHfModelInput(rawVal) : rawVal;
    if (autoClean && nextVal !== rawVal.trim() && isValidHfModelId(nextVal)) {
      setCleanedUrlNotice(nextVal);
    } else {
      setCleanedUrlNotice(null);
    }
    setModelName(nextVal);
    resetLlamaFormState();
    userTouchedLadderRef.current = false;
    lastAutoLadderKeyRef.current = '';
    if (!userPickedQuantRef.current) {
      setQuantization('auto');
    }
    if (!userPickedMaxLenRef.current) {
      setMaxModelLen(null);
    }
    const cleanedForSlug = sanitizeHfModelInput(nextVal);
    const tail = cleanedForSlug.includes('/') ? cleanedForSlug.split('/').pop() : cleanedForSlug;
    if (tail && tail.trim().length >= 2) {
      if (!userEditedSlugRef.current) {
        setEpId(makeUniqueSlug(`ep-${tail}`, endpoints));
      }
      if (!userEditedNameRef.current) {
        setEpName(tail.trim());
      }
    }
  };

  const applyRecommendationProfile = (profile: T4RecommendationProfile) => {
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
    setActiveRecTier(profile.tier);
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
    setActiveRecTier(null);
  };

  const handleSleepOptionChange = (nextSeconds: number) => {
    setSleepSeconds(nextSeconds);
    if (
      nextSeconds === SLEEP_SENTINEL_ALWAYS_ON &&
      !userTouchedCuRef.current &&
      activeBillingUnit === 'CU' &&
      ladderRateRange &&
      ladderRateRange.complete
    ) {
      const fullDay = Math.min(1000, Math.ceil((ladderRateRange.primaryRate * 24) / 10) * 10);
      if (maxDailyCu < fullDay) {
        setMaxDailyCu(fullDay);
      }
    }
  };

  const promoteGpuFromMatrix = (gpu: string) => {
    const upper = gpu.toUpperCase();
    userTouchedLadderRef.current = true;
    setFallbackTiers((prev) => {
      const idx = prev.findIndex((t) => t.accelerator.toUpperCase() === upper);
      if (idx === 0) return prev;
      if (idx > 0) {
        const picked = prev[idx];
        return [picked, ...prev.filter((_, i) => i !== idx)].slice(0, 8);
      }
      const added: AcceleratorTierSpec = {
        accelerator: upper,
        high_mem: activeSupportsHighMem && ['G4', 'H100'].includes(upper),
      };
      return [added, ...prev].slice(0, 8);
    });
  };

  const stripIncompatibleTiers = () => {
    userTouchedLadderRef.current = true;
    setFallbackTiers((prev) => {
      const filtered = prev.filter(
        (t) => tierCompatibilityMap[t.accelerator.toUpperCase()]?.status !== 'incompatible'
      );
      if (filtered.length > 0) return filtered;
      return pickDefaultLadderFromMatrix(
        preflight?.accelerator_matrix ?? [],
        providerGpuList,
        activeSupportsHighMem
      );
    });
  };

  const tzCode = SCHEDULE_TZ_OPTIONS.find((o) => o.tz === schedTz)?.code ?? 'SGT';

  // Compute human-readable submit blockers
  const blockingReasons = useMemo(() => {
    const reasons: string[] = [];
    if (!hasAdminScope) {
      reasons.push(isZh ? '缺少 endpoints:manage 或 admin 权限' : 'Requires endpoints:manage or admin scope');
    }
    if (!activeAcc) {
      reasons.push(
        isZh
          ? '请先在左侧「算力平台」接入支持端点的账号'
          : 'Connect an endpoint-capable platform account first'
      );
    }
    if (!modelIdValid) {
      reasons.push(
        isZh
          ? '模型 ID 必须为 org/repo 格式（如 unsloth/Qwen3.5-35B-A3B-GGUF）'
          : 'Model ID must use org/repo format'
      );
    }
    if (!cleanSlug) {
      reasons.push(isZh ? '接口路径标识 (Slug) 不能为空' : 'Endpoint slug is required');
    } else if (slugAlreadyExists) {
      reasons.push(
        isZh ? `接口路径 "${cleanSlug}" 已被占用，请微调` : `Slug "${cleanSlug}" already exists`
      );
    }
    if (fallbackTiers.length === 0) {
      reasons.push(isZh ? '请在抢卡阶梯中至少保留 1 个显卡档位' : 'Add at least 1 GPU tier to the ladder');
    }
    if (incompatibleTiersInLadder.length > 0) {
      const names = Array.from(new Set(incompatibleTiersInLadder.map((t) => t.accelerator))).join(', ');
      reasons.push(
        isZh
          ? `阶梯包含不兼容显卡档位 (${names})，请先移除或切换较小量化`
          : `Ladder contains incompatible GPU tier(s): ${names}`
      );
    }
    if (preflight?.status === 'incompatible' || (preflight?.blockers.length ?? 0) > 0) {
      reasons.push(
        isZh
          ? `首选显卡 ${primaryGpu} 存在确定性拦截，请调整显卡或量化`
          : `Primary GPU ${primaryGpu} has deterministic blocker(s)`
      );
    }
    if (requiresRiskyConsent && !allowRiskyDeploy) {
      reasons.push(
        isZh
          ? '请先勾选「允许尝试试部署」以确认首选或回退档位的非确定性风险'
          : 'Check the trial-deployment opt-in box for risky primary/fallback tiers'
      );
    }
    if (!Number.isFinite(maxDailyCu) || maxDailyCu < 0.5 || maxDailyCu > 1000) {
      reasons.push(isZh ? '每日 CU 上限必须在 0.5–1000 之间' : 'Daily CU cap must be 0.5–1000');
    }
    if (maxModelLen !== null && (!Number.isFinite(maxModelLen) || maxModelLen < 512 || maxModelLen > 131072)) {
      reasons.push(isZh ? '上下文长度 (max_model_len) 需在 512–131072 之间' : 'max_model_len must be 512–131072');
    }
    if (isLlamaCpp) {
      if (!Number.isFinite(nGpuLayers) || nGpuLayers < -1 || nGpuLayers > 512) {
        reasons.push(isZh ? 'n_gpu_layers 需在 -1–512 之间' : 'n_gpu_layers must be -1..512');
      }
      if (!Number.isFinite(parallelSlots) || parallelSlots < 1 || parallelSlots > 16) {
        reasons.push(isZh ? '并发槽位 (parallel_slots) 需在 1–16 之间' : 'parallel_slots must be 1..16');
      }
      if (!Number.isFinite(batchSize) || batchSize < 64 || batchSize > 4096) {
        reasons.push(isZh ? 'llama.cpp batch_size 需在 64–4096 之间' : 'batch_size must be 64..4096');
      }
      if (!Number.isFinite(ubatchSize) || ubatchSize < 32 || ubatchSize > 2048) {
        reasons.push(isZh ? 'llama.cpp ubatch_size 需在 32–2048 之间' : 'ubatch_size must be 32..2048');
      }
    }
    if (schedEnabled && schedRepeat === 'once') {
      if (!schedDate) {
        reasons.push(isZh ? '单次定时开服请选择预约日期' : 'Pick a date for one-time schedule');
      } else if (!isOnceScheduleInFuture(schedDate, schedTime || '07:30', schedTz)) {
        reasons.push(
          isZh
            ? `单次预约时间必须在 ${tzCode} 当前时间之后`
            : `One-time schedule must be in the future (${tzCode})`
        );
      }
    }
    if (schedEnabled && schedBehavior === 'hunt' && !huntEnabled) {
      reasons.push(
        isZh
          ? '定时开服选择了「0 CU 后台蹲卡」，请在上方抢卡阶梯勾选「缺卡自动蹲卡」或改选单轮尝试'
          : 'Scheduled hunt requires enabling Background Hunting in the ladder above (or switch to single attempt)'
      );
    }
    return reasons;
  }, [
    hasAdminScope,
    activeAcc,
    modelIdValid,
    cleanSlug,
    slugAlreadyExists,
    fallbackTiers.length,
    incompatibleTiersInLadder,
    preflight,
    primaryGpu,
    requiresRiskyConsent,
    allowRiskyDeploy,
    maxDailyCu,
    maxModelLen,
    isLlamaCpp,
    nGpuLayers,
    parallelSlots,
    batchSize,
    ubatchSize,
    schedEnabled,
    schedRepeat,
    schedDate,
    schedTime,
    schedTz,
    tzCode,
    schedBehavior,
    huntEnabled,
    isZh,
  ]);

  const isAccountInactive = Boolean(activeAccRecord && activeAccRecord.status !== 'active');
  const canSubmit =
    creatingMode === null && !preflightLoading && blockingReasons.length === 0;

  const handleSubmit = async (mode: 'create_only' | 'create_and_wake') => {
    if (!canSubmit) return;
    if (mode === 'create_and_wake' && isAccountInactive && activeAccRecord) {
      onNotify(
        'danger',
        isZh
          ? `账号 ${activeAccRecord.id} 当前状态为 ${activeAccRecord.status}（非活跃），请先恢复/重新授权后再启动抢卡，或选择「创建端点 (休眠 0 CU)」。`
          : `Account ${activeAccRecord.id} is '${activeAccRecord.status}' (inactive). Restore it before waking, or create sleeping (0 CU).`
      );
      return;
    }

    setCreatingMode(mode);
    try {
      const normalizedModel = sanitizeHfModelInput(modelName);
      const lifecycle = sleepOptionToLifecycle(sleepSeconds);
      const normalizedTiers = fallbackTiers.map((t) => ({
        accelerator: t.accelerator.toUpperCase(),
        high_mem: activeSupportsHighMem ? t.high_mem : false,
      }));
      const preflightMatches =
        Boolean(preflight) &&
        !preflightLoading &&
        preflight?.model_name === normalizedModel &&
        preflight?.accelerator.toUpperCase() === primaryGpu;
      const resolvedFile =
        modelFile ?? (preflightMatches ? preflight?.recommended_model_file ?? null : null);
      const resolvedRevision =
        modelRevision.trim() ||
        (preflightMatches ? preflight?.detected_revision ?? null : null);

      const schedulePayload: StudioScheduleConfig | null = schedEnabled
        ? {
            enabled: true,
            timezone: schedTz,
            repeat: schedRepeat,
            time_hhmm: schedTime || '07:30',
            once_date: schedRepeat === 'once' ? schedDate : null,
            behavior: schedBehavior,
          }
        : null;

      const created = await client.createEndpoint({
        id: cleanSlug,
        name: epName.trim() || `${normalizedModel.split('/').pop() || cleanSlug}`,
        capability: capability as CapabilityKind,
        engine,
        account_id: activeAcc,
        model_name: normalizedModel,
        model_file: isLlamaCpp ? resolvedFile : null,
        model_revision: resolvedRevision,
        quantization: isLlamaCpp ? 'auto' : quantization,
        accelerator: normalizedTiers[0].accelerator,
        accelerator_fallback: normalizedTiers,
        hunting_config: {
          enabled: huntEnabled,
          inter_tier_cooldown_seconds: Math.max(
            10,
            Math.min(120, Math.round(interTierCooldownSeconds) || 15)
          ),
          round_backoff_seconds:
            roundBackoffSeconds.length > 0
              ? roundBackoffSeconds.map((v) =>
                  Math.max(60, Math.min(3600, Math.round(v) || 90))
                )
              : [90, 180, 300, 600],
          max_duration_seconds: huntMaxSeconds,
        },
        schedule_config: schedulePayload,
        lifecycle_mode: lifecycle.lifecycle_mode,
        idle_ttl_seconds: lifecycle.idle_ttl_seconds,
        max_session_seconds: lifecycle.max_session_seconds,
        max_daily_cu: Number(maxDailyCu),
        max_model_len:
          maxModelLen ??
          (preflightMatches ? preflight?.recommended_max_model_len ?? null : null),
        engine_config: isLlamaCpp
          ? ({ ...llamaCppConfig } as Record<string, unknown>)
          : null,
        allow_risky_deploy: allowRiskyDeploy,
      });

      await onCreated(created, mode === 'create_and_wake');
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setCreatingMode(null);
    }
  };

  const selectedSleepOption = useMemo(
    () => UNIFIED_IDLE_SLEEP_OPTIONS.find((o) => o.seconds === sleepSeconds) ?? UNIFIED_IDLE_SLEEP_OPTIONS[2],
    [sleepSeconds]
  );
  const previewEndpointPath = `/api/v1/endpoints/${cleanSlug || 'ep-model'}/${protocolPath(capability)}`;

  return (
    <div className="space-y-4" data-testid="ep-structured-workbench">
      {/* Quick Fill Scenario Strip */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-0.5" data-testid="quick-scenario-strip">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-muted">
            {isZh ? '快速模板：' : 'Quick Fill:'}
          </span>
          {QUICK_SCENARIO_CHIPS.map((chip) => {
            const preset = ALL_ENDPOINT_PRESETS.find((p) => p.id === chip.slug);
            if (!preset) return null;
            const isSelected = modelName.trim() === preset.model_name;
            return (
              <button
                key={chip.slug}
                type="button"
                data-quick-scenario={chip.slug}
                onClick={() => applyPreset(preset)}
                className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs transition-all active:scale-[0.98] cursor-pointer ${
                  isSelected
                    ? 'border-brand-border bg-brand-soft text-brand font-medium'
                    : 'border-hairline bg-surface text-secondary hover:border-brand-border hover:bg-brand-soft/40 hover:text-ink'
                }`}
              >
                <span className="opacity-85">{isZh ? chip.tagZh : chip.tagEn}</span>
                <span className="font-mono text-[11.5px]">{chip.label}</span>
              </button>
            );
          })}
        </div>

        <Button variant="secondary" size="sm" onClick={onOpenPresetModal}>
          <Sparkle className="h-3.5 w-3.5 text-brand" />
          {isZh
            ? `已验证精选 (${ALL_ENDPOINT_PRESETS.length})`
            : `Verified Picks (${ALL_ENDPOINT_PRESETS.length})`}
        </Button>
      </div>

      {/* Main Two-Column Structured Deployment Workbench */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* ================= LEFT COLUMN: 5 STRUCTURED SECTIONS ================= */}
        <div className="lg:col-span-8 space-y-4">
          {/* SECTION 1: MODEL, PROTOCOL & IDENTITY */}
          <Card className="p-5 space-y-4">
            <div className="flex items-center justify-between gap-2 border-b border-hairline pb-3">
              <div className="flex items-center gap-2">
                <span className="inline-flex h-5 w-5 items-center justify-center rounded-full bg-brand-soft font-mono text-[11px] font-bold text-brand">
                  1
                </span>
                <h2 className="text-sm font-semibold text-ink">
                  {isZh ? '模型来源与接入协议' : 'Model Source & API Protocol'}
                </h2>
              </div>
              <span className="text-xs text-muted">
                {isZh ? '支持任意公开 HF 模型或 GGUF 仓库' : 'Any public Hugging Face repo or GGUF'}
              </span>
            </div>

            {/* HF Model ID / URL Auto-Cleaned Input */}
            <div className="space-y-1.5">
              <label className="block text-xs font-medium text-secondary">
                {isZh ? 'Hugging Face 模型 ID 或仓库链接' : 'Hugging Face Model ID or Repo URL'}
              </label>
              <div className="relative">
                <MagnifyingGlass className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted" />
                <input
                  type="text"
                  data-testid="ep-hf-model-input"
                  value={modelName}
                  onChange={(e) => applyModelIdChange(e.target.value, false)}
                  onBlur={(e) => {
                    const cleaned = sanitizeHfModelInput(e.target.value);
                    if (cleaned !== e.target.value) {
                      applyModelIdChange(e.target.value, true);
                    }
                  }}
                  onPaste={(e) => {
                    const pasted = e.clipboardData.getData('text');
                    if (pasted && /huggingface\.co|hf\.co|hf-mirror\.com/i.test(pasted)) {
                      e.preventDefault();
                      applyModelIdChange(pasted, true);
                    }
                  }}
                  placeholder={
                    isZh
                      ? '输入 org/repo（如 unsloth/Qwen3.5-35B-A3B-GGUF）或直接粘贴 https://huggingface.co/... 链接'
                      : 'Enter org/repo (e.g. unsloth/Qwen3.5-35B-A3B-GGUF) or paste a Hugging Face URL'
                  }
                  className={`h-10 w-full rounded-xl border bg-canvas pl-9 pr-3 font-mono text-[13.5px] text-ink placeholder:text-muted focus:bg-surface focus:outline-none transition-colors ${
                    modelIdTouchedAndInvalid
                      ? 'border-danger focus:border-danger'
                      : 'border-hairline focus:border-brand'
                  }`}
                />
              </div>

              {cleanedUrlNotice && (
                <div
                  data-testid="ep-hf-url-cleaned-notice"
                  className="flex items-center gap-1.5 text-xs text-ok"
                >
                  <Info className="h-3.5 w-3.5 shrink-0" />
                  <span>
                    {isZh
                      ? `已自动提取仓库标识：${cleanedUrlNotice}`
                      : `Cleaned HF URL to repository ID: ${cleanedUrlNotice}`}
                  </span>
                </div>
              )}

              {modelIdTouchedAndInvalid && (
                <div
                  data-testid="ep-hf-model-invalid-hint"
                  className="flex items-start gap-1.5 rounded-lg border border-danger/40 bg-danger-soft/45 px-3 py-2 text-xs text-danger"
                >
                  <WarningCircle className="h-4 w-4 shrink-0 mt-0.5" />
                  <span>
                    {isZh
                      ? '格式无效：请填写包含命名空间的 org/repo（例如 unsloth/Qwen3.5-35B-A3B-GGUF 或 Qwen/Qwen2.5-7B-Instruct-AWQ），也可以直接粘贴 Hugging Face 网页链接。'
                      : 'Invalid format: enter an org/repo ID (e.g. unsloth/Qwen3.5-35B-A3B-GGUF) or paste a Hugging Face repository URL.'}
                  </span>
                </div>
              )}
            </div>

            {/* Protocol Segmented Picker (LLM / Embedding / Rerank only) */}
            <div className="space-y-1.5">
              <span className="block text-xs font-medium text-secondary">
                {isZh ? '对外接口协议（图像生图请使用「创意工坊」）' : 'API Protocol (Use Media Studio for Images)'}
              </span>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2" data-testid="ep-protocol-group">
                {WORKBENCH_PROTOCOL_OPTIONS.map((opt) => {
                  const selected = capability === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      data-testid={`ep-protocol-${opt.id}`}
                      onClick={() => setCapability(opt.id)}
                      className={`rounded-xl border px-3 py-2.5 text-left transition-all cursor-pointer ${
                        selected
                          ? 'border-brand bg-brand-soft/65 text-ink shadow-xs'
                          : 'border-hairline bg-canvas text-secondary hover:border-brand-border hover:bg-surface'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-1.5">
                        <span className={`text-xs font-semibold ${selected ? 'text-brand' : 'text-ink'}`}>
                          {isZh ? opt.zh : opt.en}
                        </span>
                        <span className="font-mono text-[10.5px] text-muted">/{opt.pathSuffix}</span>
                      </div>
                      <p className="mt-1 text-[11px] text-muted leading-snug">
                        {isZh ? opt.hintZh : opt.hintEn}
                      </p>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Endpoint Slug & Display Name */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <label className="block space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-secondary">
                    {isZh ? '接口路径标识 (Slug)' : 'Endpoint Slug'}
                  </span>
                  {slugAlreadyExists && (
                    <span className="text-[11px] font-medium text-danger">
                      {isZh ? '标识已存在' : 'Already taken'}
                    </span>
                  )}
                </div>
                <input
                  type="text"
                  data-testid="ep-slug-input"
                  value={epId}
                  onChange={(e) => {
                    userEditedSlugRef.current = true;
                    setEpId(e.target.value);
                  }}
                  onBlur={() => {
                    const cleaned = sanitizeSlug(epId);
                    if (cleaned) setEpId(cleaned);
                  }}
                  placeholder="ep-my-model"
                  className={`h-9 w-full rounded-xl border bg-canvas px-3 font-mono text-xs text-ink focus:bg-surface focus:outline-none ${
                    slugAlreadyExists
                      ? 'border-danger focus:border-danger'
                      : 'border-hairline focus:border-brand'
                  }`}
                />
              </label>

              <label className="block space-y-1">
                <span className="text-xs font-medium text-secondary">
                  {isZh ? '显示名称（可选）' : 'Display Name (Optional)'}
                </span>
                <input
                  type="text"
                  data-testid="ep-name-input"
                  value={epName}
                  onChange={(e) => {
                    userEditedNameRef.current = true;
                    setEpName(e.target.value);
                  }}
                  placeholder="Qwen3.5-35B-A3B"
                  className="h-9 w-full rounded-xl border border-hairline bg-canvas px-3 text-xs text-ink focus:border-brand focus:bg-surface focus:outline-none"
                />
              </label>
            </div>
          </Card>

          {/* SECTION 2: SINGLE-PROBE MULTI-GPU PREFLIGHT & GGUF VARIANTS */}
          {(preflightLoading || preflight || preflightErr) && (
            <Card className="p-5 space-y-3" data-testid="ep-preflight-card">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline pb-3">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="inline-flex h-5 w-5 items-center justify-center rounded-full bg-brand-soft font-mono text-[11px] font-bold text-brand">
                    2
                  </span>
                  <h2 className="text-sm font-semibold text-ink" data-testid="ep-preflight-status">
                    {preflightLoading
                      ? isZh
                        ? '正在向 Hugging Face 探测模型格式与多卡显存矩阵…'
                        : 'Probing Hugging Face metadata & multi-GPU VRAM matrix…'
                      : preflightErr
                        ? isZh
                          ? `预检暂不可用：${preflightErr}`
                          : `Preflight unavailable: ${preflightErr}`
                        : preflight?.status === 'incompatible' || (preflight?.blockers.length ?? 0) > 0
                          ? isZh
                            ? `首选卡 ${preflight?.accelerator ?? primaryGpu} 不兼容（请点选下方绿色兼容卡或调小量化）`
                            : `Primary ${preflight?.accelerator ?? primaryGpu} incompatible (pick a green GPU below)`
                          : (preflight?.risks?.length ?? 0) > 0
                            ? isZh
                              ? `${preflight?.accelerator ?? primaryGpu} 存在非确定性风险（可勾选试部署）`
                              : `${preflight?.accelerator ?? primaryGpu} has trial-deploy risks`
                            : isZh
                              ? `${preflight?.accelerator ?? primaryGpu} 预检通过 · 已生成多卡兼容矩阵`
                              : `Pre-flight passed on ${preflight?.accelerator ?? primaryGpu}`}
                  </h2>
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
                  {preflight?.recommended_max_model_len != null && (
                    <Badge tone="neutral">ctx {preflight.recommended_max_model_len}</Badge>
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
                      {isZh ? '一键应用推荐参数' : 'Apply Recommended'}
                    </Button>
                  )}
              </div>

              {/* Multi-GPU Compatibility Matrix Strip */}
              {preflight?.accelerator_matrix && preflight.accelerator_matrix.length > 0 && (
                <div className="space-y-1.5" data-testid="ep-accelerator-matrix">
                  <div className="flex items-center justify-between text-xs text-muted">
                    <span>
                      {isZh
                        ? '多卡显存适配矩阵（点击任意兼容卡型可设为抢卡首选）：'
                        : 'Multi-GPU Compatibility Matrix (click any compatible GPU to prioritize):'}
                    </span>
                    <span className="font-mono text-[11px]">
                      {isZh ? '混合显存阶梯自动按实得卡封顶上下文' : 'Mixed-VRAM auto-clamps ctx'}
                    </span>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    {preflight.accelerator_matrix.map((item) => {
                      const accUpper = item.accelerator.toUpperCase();
                      const isPrimary = accUpper === primaryGpu;
                      const isBlocked = item.status === 'incompatible';
                      const isRisky = item.status === 'risky';
                      const isClamped = item.primary_issue_code === 'CONTEXT_ADAPTIVE_CLAMP';
                      return (
                        <button
                          key={item.accelerator}
                          type="button"
                          disabled={isBlocked}
                          data-testid={`ep-matrix-gpu-${accUpper}`}
                          title={item.primary_issue_message ?? undefined}
                          onClick={() => promoteGpuFromMatrix(accUpper)}
                          className={`rounded-xl border px-3 py-2 text-left transition-all ${
                            isBlocked
                              ? 'border-danger/40 bg-danger-soft/30 text-muted opacity-70 cursor-not-allowed'
                              : isPrimary
                                ? 'border-brand bg-brand-soft/65 shadow-xs cursor-pointer'
                                : isRisky
                                  ? 'border-warn/45 bg-warn-soft/25 hover:border-warn cursor-pointer'
                                  : 'border-ok/35 bg-ok-soft/25 hover:border-brand cursor-pointer'
                          }`}
                        >
                          <div className="flex items-center gap-1.5">
                            <span className="font-mono text-xs font-bold text-ink">
                              {accUpper}
                            </span>
                            <span className="font-mono text-[10.5px] text-muted">
                              {item.usable_vram_gb.toFixed(0)}G
                            </span>
                            {isPrimary && (
                              <span className="rounded bg-brand px-1 py-0.5 text-[9.5px] font-semibold text-white">
                                {isZh ? '首选' : 'Top'}
                              </span>
                            )}
                          </div>
                          <div
                            className={`mt-1 font-mono text-[10.5px] font-medium ${
                              isBlocked
                                ? 'text-danger'
                                : isRisky
                                  ? 'text-warn'
                                  : isClamped
                                    ? 'text-brand'
                                    : 'text-ok'
                            }`}
                          >
                            {isBlocked
                              ? item.primary_issue_code === 'OOM'
                                ? isZh
                                  ? '显存不足'
                                  : 'OOM'
                                : item.primary_issue_code || (isZh ? '不兼容' : 'Blocked')
                              : isClamped && item.recommended_max_model_len
                                ? isZh
                                  ? `自适应 ctx ${item.recommended_max_model_len}`
                                  : `ctx ≤ ${item.recommended_max_model_len}`
                                : item.headroom_gb != null
                                  ? isZh
                                    ? `余量 +${item.headroom_gb.toFixed(1)}G`
                                    : `+${item.headroom_gb.toFixed(1)}G`
                                  : isZh
                                    ? '兼容'
                                    : 'Fits'}
                          </div>
                          {item.cu_per_hour != null && (
                            <div className="font-mono text-[10px] text-muted tabular">
                              {item.cu_per_hour.toFixed(2)} CU/h
                            </div>
                          )}
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Routing Reason */}
              {preflight?.routing_reason && (
                <div data-testid="ep-routing-reason" className="text-xs text-secondary leading-relaxed">
                  <span className="font-medium text-ink">
                    {isZh ? '引擎路由说明：' : 'Routing reason: '}
                  </span>
                  {preflight.routing_reason}
                </div>
              )}

              {/* Structured VRAM Breakdown Strip */}
              {preflight?.vram_breakdown && (
                <div
                  data-testid="ep-vram-breakdown"
                  className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-xl border border-hairline bg-canvas px-3 py-2 font-mono text-[11.5px] text-secondary tabular"
                >
                  <span>
                    {isZh ? 'GPU 权重' : 'GPU Weights'}:{' '}
                    <strong className="text-ink">
                      {preflight.vram_breakdown.weights_gpu_gb.toFixed(2)} GiB
                    </strong>
                  </span>
                  {(preflight.vram_breakdown.weights_ram_gb ?? 0) > 0 && (
                    <span>
                      {isZh ? '系统 RAM 查表' : 'Host RAM Table'}:{' '}
                      <strong className="text-brand">
                        {(preflight.vram_breakdown.weights_ram_gb ?? 0).toFixed(2)} GiB
                      </strong>
                      <span className="text-muted"> (0 VRAM)</span>
                    </span>
                  )}
                  <span>
                    KV Cache:{' '}
                    <strong className="text-ink">
                      {preflight.vram_breakdown.kv_cache_gb.toFixed(2)} GiB
                    </strong>
                  </span>
                  <span>
                    {isZh ? '运行时+缓冲' : 'Runtime+Buf'}:{' '}
                    <strong className="text-ink">
                      {(
                        preflight.vram_breakdown.cuda_runtime_gb +
                        preflight.vram_breakdown.compute_buffer_gb
                      ).toFixed(2)}{' '}
                      GiB
                    </strong>
                  </span>
                  <span>
                    {isZh ? '预计总显存' : 'Est. Total'}:{' '}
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
                    {isZh ? '预计剩余' : 'Headroom'}:{' '}
                    {preflight.vram_breakdown.headroom_gb >= 0 ? '+' : ''}
                    {preflight.vram_breakdown.headroom_gb.toFixed(2)} GiB
                  </span>
                </div>
              )}

              {/* Generalized Target-GPU 4-Tier Strategy Recommendations */}
              {targetRecs.length > 0 && (
                <div className="space-y-1.5" data-testid="ep-t4-recommendations">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="text-[11.5px] font-medium text-secondary">
                      {isZh
                        ? `${preflight?.accelerator ?? primaryGpu} 智能推荐策略：`
                        : `${preflight?.accelerator ?? primaryGpu} Strategy Presets:`}
                    </span>
                    {targetRecs.map((rec) => {
                      const isPicked = activeRecTier === rec.tier;
                      return (
                        <button
                          key={rec.tier}
                          type="button"
                          data-testid={`t4-tier-${rec.tier}`}
                          onClick={() => applyRecommendationProfile(rec)}
                          title={rec.performance_note || rec.label}
                          className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[11.5px] transition-all cursor-pointer ${
                            isPicked
                              ? 'border-brand bg-brand-soft text-brand font-semibold shadow-xs'
                              : 'border-hairline bg-canvas text-ink hover:border-brand-border hover:bg-brand-soft/40'
                          }`}
                        >
                          <span>{formatT4StrategyTier(rec.tier, locale)}</span>
                          <span className="font-mono text-[11px] opacity-80">
                            {rec.quant_type} · ctx {rec.max_model_len}
                          </span>
                          {rec.requires_risky_override && (
                            <span className="text-warn font-medium">
                              {isZh ? '试部署' : 'risk'}
                            </span>
                          )}
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* GGUF Quantization Variants Selector */}
              {preflight?.gguf_variants && preflight.gguf_variants.length > 0 && (
                <div className="space-y-1.5" data-testid="ep-gguf-variants">
                  <div className="flex items-center justify-between text-[11.5px]">
                    <span className="font-medium text-secondary">
                      {isZh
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
                            setActiveRecTier(null);
                            setAllowRiskyDeploy(false);
                            lastAutoLadderKeyRef.current = '';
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
                              : 'border-hairline bg-canvas hover:border-brand-border hover:bg-brand-soft/30'
                          }`}
                        >
                          <div className="flex items-center justify-between gap-1.5">
                            <span className="font-mono text-xs font-semibold text-ink">
                              {v.quant_type}
                            </span>
                            {v.estimated_total_vram_gb == null && v.shards_complete ? (
                              <Badge tone="neutral" mono={false}>
                                GGUF
                              </Badge>
                            ) : (
                              <Badge tone={verificationTone(v.verification_status)} mono={false}>
                                {formatVerificationStatus(v.verification_status, locale)}
                              </Badge>
                            )}
                          </div>
                          <div className="mt-1 truncate font-mono text-[11px] text-muted">
                            {formatShortFileName(v.model_file)}
                          </div>
                          <div className="mt-1.5 flex items-center justify-between gap-1 font-mono text-[11px] text-secondary tabular">
                            <span>
                              {v.size_gb.toFixed(2)} GiB
                              {v.shard_count > 1
                                ? isZh
                                  ? ` · ${v.shard_count} 分片`
                                  : ` · ${v.shard_count} shards`
                                : ''}
                            </span>
                            {v.estimated_total_vram_gb != null && (
                              <span>
                                ~{v.estimated_total_vram_gb.toFixed(1)}G
                                {v.headroom_gb != null
                                  ? ` (${v.headroom_gb >= 0 ? '+' : ''}${v.headroom_gb.toFixed(1)}G)`
                                  : ''}
                                {(v.estimated_ram_gb ?? 0) > 0
                                  ? ` · RAM ${(v.estimated_ram_gb ?? 0).toFixed(1)}G`
                                  : ''}
                              </span>
                            )}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Blockers */}
              {preflight?.blockers.map((b, idx) => (
                <div key={`blk-${idx}`} className="text-xs text-danger leading-relaxed">
                  <strong>[{b.code}]</strong> {b.message}
                  {b.suggestion ? ` — ${b.suggestion}` : ''}
                </div>
              ))}

              {/* Trial-Deploy Risks Opt-In (Primary & Risky Fallback Tiers) */}
              {requiresRiskyConsent && (
                <div className="space-y-1.5 rounded-xl border border-warn/40 bg-warn-soft/25 p-3 text-xs">
                  {preflight?.risks?.map((r, idx) => (
                    <div key={`risk-${idx}`} className="text-warn leading-relaxed">
                      <strong>[{r.code}]</strong> {r.message}
                      {r.suggestion ? ` — ${r.suggestion}` : ''}
                    </div>
                  ))}
                  {riskyTiersInLadder
                    .filter((item) => item.accelerator.toUpperCase() !== primaryGpu)
                    .map((item) => (
                      <div key={`fb-risk-${item.accelerator}`} className="text-warn leading-relaxed">
                        <strong>
                          [{item.accelerator} · {item.primary_issue_code || 'RISKY'}]
                        </strong>{' '}
                        {item.primary_issue_message ||
                          (isZh
                            ? `回退档位 ${item.accelerator} 存在试部署风险`
                            : `Fallback tier ${item.accelerator} has trial-deploy risk`)}
                      </div>
                    ))}
                  {(preflight?.blockers.length ?? 0) === 0 && incompatibleTiersInLadder.length === 0 && (
                    <label className="mt-1 flex items-center gap-2 font-medium text-ink cursor-pointer">
                      <input
                        type="checkbox"
                        data-testid="ep-allow-risky-checkbox"
                        checked={allowRiskyDeploy}
                        onChange={(e) => setAllowRiskyDeploy(e.target.checked)}
                        className="h-4 w-4 rounded border-hairline accent-brand cursor-pointer"
                      />
                      <span>
                        {isZh
                          ? '我已知晓上述（含回退档位）非确定性风险，允许尝试试部署'
                          : 'I understand these primary/fallback non-deterministic risks and opt in to a trial deployment'}
                      </span>
                    </label>
                  )}
                </div>
              )}

              {/* Warnings */}
              {preflight?.warnings.map((w, idx) => (
                <div key={`warn-${idx}`} className="text-xs text-secondary leading-relaxed">
                  <strong>[{w.code}]</strong> {w.message}
                  {w.suggestion ? ` — ${w.suggestion}` : ''}
                </div>
              ))}

              {/* OOM Suggestions */}
              {preflight?.oom_suggestions && preflight.oom_suggestions.length > 0 && (
                <div
                  data-testid="ep-oom-suggestions"
                  className="rounded-xl border border-hairline bg-canvas px-3 py-2 text-xs space-y-1"
                >
                  <div className="font-medium text-ink">
                    {isZh ? '可执行显存优化建议：' : 'Actionable VRAM Suggestions:'}
                  </div>
                  <ul className="list-disc pl-4 space-y-0.5 text-secondary">
                    {preflight.oom_suggestions.map((tip, idx) => (
                      <li key={`oom-${idx}`}>{tip}</li>
                    ))}
                  </ul>
                </div>
              )}
            </Card>
          )}

          {/* SECTION 3: COMPUTE ACCOUNT & FIRST-CLASS GPU HUNTING LADDER */}
          <Card className="p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline pb-3">
              <div className="flex items-center gap-2">
                <span className="inline-flex h-5 w-5 items-center justify-center rounded-full bg-brand-soft font-mono text-[11px] font-bold text-brand">
                  3
                </span>
                <h2 className="text-sm font-semibold text-ink">
                  {isZh ? '算力账号与显卡抢卡阶梯' : 'Compute Account & GPU Hunting Ladder'}
                </h2>
              </div>
              <span className="text-xs text-muted">
                {isZh ? '按优先级依次探测，缺卡自动 0 CU 后台蹲卡' : 'Tries tiers in order; 0 CU background hunt'}
              </span>
            </div>

            {/* Compute Account Picker (uses activeAcc cleanly) */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-secondary">
                  {isZh ? '绑定算力账号' : 'Compute Account'}
                </span>
                {activeAccRecord && (
                  <span className="font-mono text-[11.5px] text-muted tabular">
                    {isZh ? '余额：' : 'Balance: '}
                    {formatAccountBalance(activeAccRecord, providers, locale)}
                  </span>
                )}
              </div>
              <div className="relative">
                <select
                  data-testid="ep-account-select"
                  value={activeAcc}
                  onChange={(e) => setAccountId(e.target.value)}
                  className="h-9 w-full appearance-none rounded-xl border border-hairline bg-canvas pl-3 pr-8 font-mono text-xs text-ink focus:border-brand focus:bg-surface focus:outline-none cursor-pointer"
                >
                  {accounts.length === 0 ? (
                    <option value="">
                      {isZh ? '请先在左侧「算力平台」页接入账号' : 'Connect a platform in Platforms first'}
                    </option>
                  ) : (
                    accounts.map((a) => {
                      const supported = providerSupportsEndpoints(a.provider, providers);
                      const statusTag =
                        a.status === 'frozen'
                          ? isZh
                            ? ' · 已冻结'
                            : ' · frozen'
                          : a.status === 'auth_expired'
                            ? isZh
                              ? ' · 授权过期'
                              : ' · auth expired'
                            : a.status === 'disabled'
                              ? isZh
                                ? ' · 已停用'
                                : ' · disabled'
                              : '';
                      return (
                        <option key={a.id} value={a.id} disabled={!supported}>
                          {a.id} ({a.provider}
                          {!supported ? (isZh ? ' · 仅批处理' : ' · batch only') : ''}
                          {statusTag})
                        </option>
                      );
                    })
                  )}
                </select>
                <CaretDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
              </div>

              {isAccountInactive && activeAccRecord && (
                <div className="flex items-center gap-1.5 rounded-lg border border-warn/40 bg-warn-soft/30 px-3 py-1.5 text-xs text-warn">
                  <WarningCircle className="h-3.5 w-3.5 shrink-0" />
                  <span>
                    {isZh
                      ? `该账号当前状态为 ${activeAccRecord.status}（非活跃，可先创建 0 CU 端点，恢复活跃后再启动抢卡）。`
                      : `Account is '${activeAccRecord.status}' (inactive). You can create a sleeping 0 CU endpoint and activate before waking.`}
                  </span>
                </div>
              )}
            </div>

            {/* Incompatible Ladder Tier Guard */}
            {incompatibleTiersInLadder.length > 0 && (
              <div
                data-testid="ep-incompatible-tiers-banner"
                className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-danger/45 bg-danger-soft/45 px-3 py-2 text-xs text-danger"
              >
                <div className="flex items-center gap-1.5 min-w-0">
                  <ShieldWarning className="h-4 w-4 shrink-0" />
                  <span>
                    {isZh
                      ? `阶梯中包含模型无法运行的显卡档位（${Array.from(
                          new Set(incompatibleTiersInLadder.map((t) => t.accelerator))
                        ).join(', ')}），提交将被预检拦截。`
                      : `Ladder includes incompatible GPU tier(s): ${Array.from(
                          new Set(incompatibleTiersInLadder.map((t) => t.accelerator))
                        ).join(', ')}.`}
                  </span>
                </div>
                <Button variant="secondary" size="sm" onClick={stripIncompatibleTiers}>
                  {isZh ? '一键移除不兼容档位' : 'Remove Incompatible'}
                </Button>
              </div>
            )}

            {/* Always-Visible Full HuntingLadderEditor (no standalone GPU select conflict) */}
            <HuntingLadderEditor
              locale={locale}
              availableAccelerators={providerGpuList}
              supportsHighMem={activeSupportsHighMem}
              templates={ENDPOINT_HUNTING_TEMPLATES}
              tierCompatibilityMap={tierCompatibilityMap}
              tiers={fallbackTiers}
              onChangeTiers={(next) => {
                userTouchedLadderRef.current = true;
                setFallbackTiers(next);
              }}
              huntEnabled={huntEnabled}
              onChangeHuntEnabled={setHuntEnabled}
              huntMaxSeconds={huntMaxSeconds}
              onChangeHuntMaxSeconds={setHuntMaxSeconds}
              interTierCooldownSeconds={interTierCooldownSeconds}
              onChangeInterTierCooldownSeconds={setInterTierCooldownSeconds}
              roundBackoffSeconds={roundBackoffSeconds}
              onChangeRoundBackoffSeconds={setRoundBackoffSeconds}
            />
          </Card>

          {/* SECTION 4: UNIFIED IDLE SLEEP, DYNAMIC CU GUARDRAIL & SCHEDULED WAKE */}
          <Card className="p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline pb-3">
              <div className="flex items-center gap-2">
                <span className="inline-flex h-5 w-5 items-center justify-center rounded-full bg-brand-soft font-mono text-[11px] font-bold text-brand">
                  4
                </span>
                <h2 className="text-sm font-semibold text-ink">
                  {isZh ? '休眠保卡、每日消耗护栏与定时开服' : 'Idle Sleep, Daily Budget Guardrail & Schedule'}
                </h2>
              </div>
              <span className="text-xs text-muted">
                {isZh ? '与创意工坊统一保卡模型' : 'Unified Studio keep-GPU lifecycle'}
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              {/* Unified Idle Auto-Sleep Selector */}
              <div className="space-y-1.5">
                <label className="block text-xs font-medium text-secondary">
                  {isZh ? '空闲自动休眠（保卡时长）' : 'Idle Auto-Sleep Policy'}
                </label>
                <div className="relative">
                  <select
                    data-testid="ep-idle-sleep-select"
                    value={sleepSeconds}
                    onChange={(e) => handleSleepOptionChange(Number(e.target.value))}
                    className="h-9 w-full appearance-none rounded-xl border border-hairline bg-canvas pl-3 pr-8 text-xs text-ink focus:border-brand focus:bg-surface focus:outline-none cursor-pointer"
                  >
                    {UNIFIED_IDLE_SLEEP_OPTIONS.map((opt) => (
                      <option key={opt.seconds} value={opt.seconds}>
                        {isZh ? opt.zh : opt.en}
                      </option>
                    ))}
                  </select>
                  <CaretDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                </div>
                <p className="text-[11px] text-muted leading-relaxed">
                  {isZh ? selectedSleepOption.hintZh : selectedSleepOption.hintEn}
                </p>
              </div>

              {/* Dynamic Daily CU Guardrail (0.5 - 1000) */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between text-xs">
                  <label className="font-medium text-secondary">
                    {isZh ? '每日消耗上限 (0.5–1000 CU)' : 'Daily CU Cap (0.5–1000)'}
                  </label>
                  {ladderRateRange && ladderRateRange.complete && activeBillingUnit === 'CU' && (
                    <span className="font-mono text-[11px] text-muted tabular">
                      {ladderRateRange.minRate === ladderRateRange.maxRate
                        ? `${ladderRateRange.primaryRate.toFixed(2)} CU/h`
                        : `${ladderRateRange.minRate.toFixed(1)}–${ladderRateRange.maxRate.toFixed(1)} CU/h`}
                    </span>
                  )}
                </div>
                <div className="relative">
                  <input
                    type="number"
                    min={0.5}
                    max={1000}
                    step={0.5}
                    data-testid="ep-max-daily-cu-input"
                    value={maxDailyCu}
                    onChange={(e) => {
                      userTouchedCuRef.current = true;
                      setMaxDailyCu(Number(e.target.value));
                    }}
                    className="h-9 w-full rounded-xl border border-hairline bg-canvas pl-3 pr-11 font-mono text-xs text-ink focus:border-brand focus:bg-surface focus:outline-none tabular"
                  />
                  <span className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 font-mono text-[11px] text-muted">
                    CU
                  </span>
                </div>

                {/* 4-Step Dynamic Ladder CU Presets (CU providers with known rates only) */}
                {dynamicCuChips.length > 0 && (
                  <div className="flex flex-wrap items-center gap-1.5 pt-0.5" data-testid="ep-cu-preset-chips">
                    {dynamicCuChips.map((chip) => {
                      const activeChip = Math.abs(maxDailyCu - chip.value) < 0.01;
                      return (
                        <button
                          key={chip.value}
                          type="button"
                          onClick={() => {
                            userTouchedCuRef.current = true;
                            setMaxDailyCu(chip.value);
                          }}
                          title={chip.hint}
                          className={`rounded-lg border px-2 py-0.5 font-mono text-[11px] transition-colors cursor-pointer ${
                            activeChip
                              ? 'border-brand bg-brand-soft text-brand font-semibold'
                              : 'border-hairline bg-canvas text-secondary hover:border-brand-border hover:text-ink'
                          }`}
                        >
                          {chip.label}
                        </button>
                      );
                    })}
                  </div>
                )}
                <p className="text-[11px] text-muted leading-relaxed">{coverageText}</p>
              </div>
            </div>

            {(isLowBudgetWarn || isAlwaysOnShortBudgetWarn) && (
              <div
                data-testid="ep-low-budget-warning"
                className="flex items-start gap-2 rounded-xl border border-warn/45 bg-warn-soft/30 px-3 py-2 text-xs text-warn"
              >
                <WarningCircle className="h-4 w-4 shrink-0 mt-0.5" />
                <span>
                  {isLowBudgetWarn
                    ? isZh
                      ? `当前每日上限 (${maxDailyCu} CU) 不足最高档显卡 (${ladderRateRange?.maxGpu} ≈ ${ladderRateRange?.maxRate.toFixed(1)} CU/h) 运行 1 小时，抢到大卡后可能很快触发预算熔断休眠。`
                      : `Daily cap (${maxDailyCu} CU) covers < 1h on top tier ${ladderRateRange?.maxGpu} (~${ladderRateRange?.maxRate.toFixed(1)} CU/h).`
                    : isZh
                      ? `已选 24h 常驻模式，当前 ${maxDailyCu} CU 不足 ${ladderRateRange?.primaryGpu} 全天消耗（约 ${((ladderRateRange?.primaryRate ?? 0) * 24).toFixed(0)} CU/24h），达到上限后将自动暂停且不跨天复启。`
                      : `24h Always-On selected: ${maxDailyCu} CU covers less than 24h on ${ladderRateRange?.primaryGpu}; endpoint pauses when capped.`}
                </span>
              </div>
            )}

            {/* Optional Scheduled Auto-Wake (SGT / JST) */}
            <div
              className={`rounded-xl border p-3.5 space-y-3 transition-colors ${
                schedEnabled
                  ? 'border-brand-border bg-brand-soft/20'
                  : 'border-hairline bg-canvas/80'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 text-xs font-semibold text-ink">
                  <Clock className="h-4 w-4 text-brand" />
                  <span>{isZh ? '定时自动抢卡开服（可选 · SGT / JST）' : 'Scheduled Auto-Wake (Optional · SGT / JST)'}</span>
                </div>
                <label className="inline-flex items-center gap-1.5 text-xs text-secondary cursor-pointer">
                  <input
                    type="checkbox"
                    data-testid="ep-schedule-toggle"
                    checked={schedEnabled}
                    onChange={(e) => setSchedEnabled(e.target.checked)}
                    className="rounded border-hairline accent-brand"
                  />
                  <span>{isZh ? '启用定时' : 'Enable'}</span>
                </label>
              </div>

              {schedEnabled && (
                <div className="space-y-3">
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                    <label className="block space-y-1">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="font-medium text-secondary">{isZh ? '时区' : 'Timezone'}</span>
                        <span className="font-mono text-muted tabular">
                          {liveClock} {tzCode}
                        </span>
                      </div>
                      <select
                        value={schedTz}
                        onChange={(e) => {
                          const nextTz = e.target.value as StudioScheduleTimezone;
                          setSchedTz(nextTz);
                          if (!userPickedSchedDateRef.current) {
                            setSchedDate(defaultTomorrowDate(nextTz));
                          }
                        }}
                        className="h-8 w-full rounded-lg border border-hairline bg-surface px-2 text-xs text-ink focus:border-brand focus:outline-none"
                      >
                        {SCHEDULE_TZ_OPTIONS.map((item) => (
                          <option key={item.tz} value={item.tz}>
                            {isZh ? item.zh : item.en}
                          </option>
                        ))}
                      </select>
                    </label>

                    <label className="block space-y-1">
                      <span className="text-[11px] font-medium text-secondary">
                        {isZh ? '重复周期' : 'Repeat'}
                      </span>
                      <select
                        value={schedRepeat}
                        onChange={(e) => setSchedRepeat(e.target.value as StudioScheduleRepeat)}
                        className="h-8 w-full rounded-lg border border-hairline bg-surface px-2 text-xs text-ink focus:border-brand focus:outline-none"
                      >
                        <option value="daily">{isZh ? '每天定时' : 'Every day'}</option>
                        <option value="weekdays">{isZh ? '工作日（周一至周五）' : 'Weekdays (Mon–Fri)'}</option>
                        <option value="once">{isZh ? '单次预约' : 'One-time'}</option>
                      </select>
                    </label>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                    <label className="block space-y-1">
                      <span className="text-[11px] font-medium text-secondary">
                        {isZh ? `启动时间 (${tzCode})` : `Wake Time (${tzCode})`}
                      </span>
                      <input
                        type="time"
                        value={schedTime}
                        onChange={(e) => setSchedTime(e.target.value)}
                        className="h-8 w-full rounded-lg border border-hairline bg-surface px-2.5 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                      />
                    </label>

                    {schedRepeat === 'once' && (
                      <label className="block space-y-1">
                        <span className="text-[11px] font-medium text-secondary">
                          {isZh ? '预约日期' : 'Date'}
                        </span>
                        <input
                          type="date"
                          value={schedDate}
                          onChange={(e) => {
                            userPickedSchedDateRef.current = true;
                            setSchedDate(e.target.value);
                          }}
                          className="h-8 w-full rounded-lg border border-hairline bg-surface px-2.5 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                        />
                      </label>
                    )}

                    <label className={`block space-y-1 ${schedRepeat === 'once' ? '' : 'sm:col-span-2'}`}>
                      <span className="text-[11px] font-medium text-secondary">
                        {isZh ? '缺卡时行为' : 'If GPU Busy'}
                      </span>
                      <select
                        value={schedBehavior}
                        onChange={(e) => {
                          const next = e.target.value as StudioScheduleBehavior;
                          setSchedBehavior(next);
                          if (next === 'hunt' && !huntEnabled) {
                            setHuntEnabled(true);
                          }
                        }}
                        className="h-8 w-full rounded-lg border border-hairline bg-surface px-2 text-xs text-ink focus:border-brand focus:outline-none"
                      >
                        <option value="hunt">
                          {isZh ? '沿阶梯转 0 CU 后台蹲卡' : 'Enter 0 CU background hunt'}
                        </option>
                        <option value="once">
                          {isZh ? '仅尝试一轮，无卡则放弃' : 'Single ladder attempt only'}
                        </option>
                      </select>
                    </label>
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="text-[11px] text-muted">{isZh ? '常用时段：' : 'Quick:'}</span>
                    {[
                      { t: '06:30', zh: '06:30 错峰抢大卡', en: '06:30 Off-Peak' },
                      { t: '08:30', zh: '08:30 开工预热', en: '08:30 Morning' },
                      { t: '20:00', zh: '20:00 晚间使用', en: '20:00 Evening' },
                    ].map((q) => (
                      <button
                        key={q.t}
                        type="button"
                        onClick={() => setSchedTime(q.t)}
                        className="rounded-lg border border-brand-border/70 bg-surface px-2 py-0.5 text-[11px] font-medium text-brand hover:bg-brand-soft cursor-pointer"
                      >
                        {isZh ? q.zh : q.en}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </Card>

          {/* SECTION 5: COLLAPSIBLE ENGINE-SPECIFIC PARAMETERS */}
          <Card className="overflow-hidden">
            <button
              type="button"
              data-testid="toggle-advanced-engine"
              onClick={() => setAdvancedOpen((o) => !o)}
              className="flex w-full items-center justify-between gap-2 px-5 py-3.5 text-left hover:bg-canvas/70 transition-colors cursor-pointer"
            >
              <div className="flex items-center gap-2 text-xs font-semibold text-ink">
                <SlidersHorizontal className="h-4 w-4 text-brand" />
                <span>
                  {isZh
                    ? `高级推理引擎参数（当前自动匹配：${effectiveEngine}）`
                    : `Advanced Engine Parameters (resolved: ${effectiveEngine})`}
                </span>
              </div>
              <CaretDown
                className={`h-4 w-4 text-muted transition-transform ${advancedOpen ? 'rotate-180' : ''}`}
              />
            </button>

            {advancedOpen && (
              <div
                data-testid="advanced-engine-panel"
                className="border-t border-hairline bg-canvas/55 p-5 space-y-4 animate-panel"
              >
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                  <label className="block space-y-1">
                    <span className="text-xs font-medium text-secondary">
                      {isZh ? '推理引擎' : 'Inference Engine'}
                    </span>
                    <select
                      data-testid="advanced-engine-select"
                      value={engine}
                      onChange={(e) => setEngine(e.target.value as EngineKind)}
                      className="h-9 w-full rounded-xl border border-hairline bg-surface px-3 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                    >
                      <option value="auto">{formatEngineLabel('auto', locale)}</option>
                      <option value="llamacpp">{formatEngineLabel('llamacpp', locale)}</option>
                      <option value="vllm">{formatEngineLabel('vllm', locale)}</option>
                      <option value="strata">strata</option>
                      <option value="magnitude">magnitude</option>
                    </select>
                  </label>

                  <label className="block space-y-1">
                    <span className="text-xs font-medium text-secondary">
                      {isLlamaCpp
                        ? isZh
                          ? '单槽位上下文 (max_model_len)'
                          : 'Per-Slot Context'
                        : isZh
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
                      className="h-9 w-full rounded-xl border border-hairline bg-surface px-3 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                    />
                  </label>

                  {!isLlamaCpp ? (
                    <label className="block space-y-1">
                      <span className="text-xs font-medium text-secondary">
                        {isZh ? 'vLLM 精度 / 量化' : 'vLLM Quantization'}
                      </span>
                      <select
                        data-testid="advanced-vllm-quant-select"
                        value={quantization}
                        onChange={(e) => {
                          userPickedQuantRef.current = true;
                          setQuantization(e.target.value);
                        }}
                        className="h-9 w-full rounded-xl border border-hairline bg-surface px-3 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                      >
                        {['auto', 'fp16', 'bf16', 'awq', 'gptq', 'fp8'].map((q) => (
                          <option key={q} value={q}>
                            {q}
                          </option>
                        ))}
                      </select>
                    </label>
                  ) : (
                    <label className="block space-y-1">
                      <span className="text-xs font-medium text-secondary">
                        {isZh ? '仓库 Revision 固定' : 'Pinned Revision'}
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
                        className="h-9 w-full rounded-xl border border-hairline bg-surface px-3 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                      />
                    </label>
                  )}
                </div>

                {isLlamaCpp ? (
                  <div
                    data-testid="advanced-llamacpp-params"
                    className="rounded-xl border border-brand-border/40 bg-surface p-3.5 space-y-3"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                      <span className="font-semibold text-brand">
                        {isZh ? 'llama.cpp (GGUF CUDA) 专属推理参数' : 'llama.cpp (GGUF CUDA) Parameters'}
                      </span>
                      <span className="font-mono text-[11px] text-muted">
                        {isZh ? '总 KV = 单槽位上下文 × 并发槽位' : 'Total KV = per-slot ctx × parallel'}
                      </span>
                    </div>

                    <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                      <label className="block space-y-1 sm:col-span-2">
                        <span className="text-xs font-medium text-secondary">
                          {isZh ? 'GGUF 权重文件 (model_file)' : 'GGUF File (model_file)'}
                        </span>
                        {preflight?.gguf_variants && preflight.gguf_variants.length > 0 ? (
                          <select
                            data-testid="advanced-gguf-file-select"
                            value={selectedModelFile ?? ''}
                            onChange={(e) => {
                              const v = e.target.value || null;
                              userPickedFileRef.current = Boolean(v);
                              setModelFile(v);
                              setActiveRecTier(null);
                            }}
                            className="h-9 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-xs text-ink focus:border-brand focus:outline-none"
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
                            placeholder="e.g. Qwen3.5-35B-A3B-Q4_K_M.gguf"
                            className="h-9 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                          />
                        )}
                      </label>

                      <label className="block space-y-1">
                        <span className="text-xs font-medium text-secondary">
                          {isZh ? 'GPU 层数 (-ngl, -1=全卸载)' : 'GPU Layers (-1=All)'}
                        </span>
                        <input
                          type="number"
                          min={-1}
                          max={512}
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

                    <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
                      <label className="block space-y-1">
                        <span className="text-xs font-medium text-secondary">
                          {isZh ? '并发槽位' : 'Parallel'}
                        </span>
                        <input
                          type="number"
                          min={1}
                          max={16}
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
                        <span className="text-xs font-medium text-secondary">Batch</span>
                        <input
                          type="number"
                          min={64}
                          max={4096}
                          step={64}
                          value={batchSize}
                          onChange={(e) => {
                            llamaParamsTouchedRef.current = true;
                            const n = Number(e.target.value);
                            if (Number.isFinite(n)) setBatchSize(Math.trunc(n));
                          }}
                          className="h-9 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                        />
                      </label>
                      <label className="block space-y-1">
                        <span className="text-xs font-medium text-secondary">uBatch</span>
                        <input
                          type="number"
                          min={32}
                          max={2048}
                          step={32}
                          value={ubatchSize}
                          onChange={(e) => {
                            llamaParamsTouchedRef.current = true;
                            const n = Number(e.target.value);
                            if (Number.isFinite(n)) setUbatchSize(Math.trunc(n));
                          }}
                          className="h-9 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                        />
                      </label>
                      <label className="block space-y-1">
                        <span className="text-xs font-medium text-secondary">KV Cache</span>
                        <select
                          data-testid="advanced-llamacpp-kv-type"
                          value={kvCacheType}
                          onChange={(e) => {
                            llamaParamsTouchedRef.current = true;
                            setKvCacheType(e.target.value as KvCacheType);
                          }}
                          className="h-9 w-full rounded-xl border border-hairline bg-canvas px-2.5 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                        >
                          <option value="f16">f16</option>
                          <option value="q8_0">q8_0</option>
                          <option value="q4_0">q4_0</option>
                        </select>
                      </label>
                      <label className="flex items-end pb-2 gap-2 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={flashAttn}
                          onChange={(e) => {
                            llamaParamsTouchedRef.current = true;
                            setFlashAttn(e.target.checked);
                          }}
                          className="h-4 w-4 rounded border-hairline accent-brand"
                        />
                        <span className="text-xs font-medium text-secondary">Flash Attn</span>
                      </label>
                    </div>
                  </div>
                ) : (
                  <label className="block space-y-1 max-w-sm">
                    <span className="text-xs font-medium text-secondary">
                      {isZh ? '仓库 Revision（可选提交哈希）' : 'Repository Revision (optional SHA)'}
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
                )}
              </div>
            )}
          </Card>
        </div>

        {/* ================= RIGHT COLUMN: STICKY LIVE SUMMARY & DUAL CTAs ================= */}
        <div className="lg:col-span-4 lg:sticky lg:top-6 space-y-4">
          <Card className="p-5 space-y-4" data-testid="ep-summary-sidebar">
            <div className="flex items-start gap-3 border-b border-hairline pb-3.5">
              <ModelBrandLogo logoKey={resolveLogoKeyForModelId(modelName)} size="md" />
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-sm font-semibold text-ink truncate">
                    {epName.trim() || modelName.split('/').pop() || (isZh ? '未命名模型' : 'Model')}
                  </span>
                  <Badge tone="brand">{effectiveEngine}</Badge>
                </div>
                <p className="mt-0.5 font-mono text-[11px] text-muted truncate">
                  {modelName.trim() || 'org/repo'}
                </p>
              </div>
            </div>

            {/* Live Route Preview */}
            <div className="rounded-xl border border-hairline bg-canvas px-3 py-2 font-mono text-[11.5px] text-secondary break-all">
              <span className="font-semibold text-brand mr-1.5">POST</span>
              {previewEndpointPath}
            </div>

            {/* Summary Metrics Grid */}
            <div className="space-y-2.5 text-xs">
              {/* Hunting Ladder Summary */}
              <div className="space-y-1">
                <div className="flex items-center justify-between text-muted">
                  <span>{isZh ? '抢卡阶梯' : 'GPU Hunting Ladder'}</span>
                  <span className="font-mono text-[11px]">
                    {huntEnabled
                      ? isZh
                        ? `蹲卡 ≤ ${Math.round(huntMaxSeconds / 60)}m (0 CU)`
                        : `Hunt ≤ ${Math.round(huntMaxSeconds / 60)}m`
                      : isZh
                        ? '仅探测一轮'
                        : 'Single pass'}
                  </span>
                </div>
                <div className="flex flex-wrap items-center gap-1">
                  {fallbackTiers.length === 0 ? (
                    <span className="text-danger">{isZh ? '未配置显卡档位' : 'No tiers'}</span>
                  ) : (
                    fallbackTiers.map((t, idx) => {
                      const compat = tierCompatibilityMap[t.accelerator.toUpperCase()];
                      const isBad = compat?.status === 'incompatible';
                      return (
                        <span
                          key={`${t.accelerator}-${idx}`}
                          className={`inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 font-mono text-[11px] ${
                            isBad
                              ? 'border-danger/50 bg-danger-soft/45 text-danger'
                              : 'border-hairline bg-canvas text-ink'
                          }`}
                        >
                          <span>{t.accelerator}</span>
                          {t.high_mem && <span className="text-[9.5px] text-brand">HM</span>}
                        </span>
                      );
                    })
                  )}
                </div>
                {clampedTiersInLadder.length > 0 && (
                  <p className="text-[11px] text-brand leading-snug">
                    {isZh
                      ? `混合显存保护：若落到 ${clampedTiersInLadder
                          .map((c) => `${c.accelerator} (ctx≤${c.recommended_max_model_len})`)
                          .join(' / ')} 将自动封顶上下文防 OOM。`
                      : `Adaptive ctx clamp on ${clampedTiersInLadder
                          .map((c) => `${c.accelerator} (≤${c.recommended_max_model_len})`)
                          .join(' / ')}.`}
                  </p>
                )}
              </div>

              {/* Rate & Daily Budget */}
              <div className="flex items-center justify-between border-t border-hairline pt-2.5">
                <span className="text-muted">{isZh ? '预估消耗速率' : 'Est. Burn Rate'}</span>
                <span className="font-mono font-semibold text-ink tabular">
                  {ladderRateRange && ladderRateRange.complete && activeBillingUnit === 'CU'
                    ? ladderRateRange.minRate === ladderRateRange.maxRate
                      ? `${ladderRateRange.primaryRate.toFixed(2)} CU/h`
                      : `${ladderRateRange.minRate.toFixed(2)} ~ ${ladderRateRange.maxRate.toFixed(2)} CU/h`
                    : activeBillingUnit === 'CU'
                      ? isZh
                        ? '按平台实时费率'
                        : 'Platform rate'
                      : activeBillingUnit}
                </span>
              </div>

              <div className="flex items-center justify-between">
                <span className="text-muted">{isZh ? '每日护栏上限' : 'Daily Cap'}</span>
                <span className="font-mono font-semibold text-ink tabular">
                  {Number.isFinite(maxDailyCu) ? maxDailyCu : '--'} CU
                </span>
              </div>

              <div className="flex items-center justify-between text-[11.5px]">
                <span className="text-muted">{isZh ? '单日可覆盖时长' : 'Est. Coverage'}</span>
                <span className="text-secondary text-right">{coverageText}</span>
              </div>

              {/* Sleep & Schedule */}
              <div className="flex items-center justify-between border-t border-hairline pt-2.5">
                <span className="text-muted">{isZh ? '休眠 / 保活' : 'Sleep / Keep-Alive'}</span>
                <span className="font-medium text-ink text-right">
                  {sleepSeconds === SLEEP_SENTINEL_ALWAYS_ON
                    ? isZh
                      ? '24h 常驻自愈'
                      : '24h Always-On'
                    : sleepSeconds <= 0
                      ? isZh
                        ? '仅手动/护栏休眠'
                        : 'Manual / CU Cap'
                      : isZh
                        ? `空闲 ${sleepSeconds >= 3600 ? `${sleepSeconds / 3600}h` : `${Math.round(sleepSeconds / 60)}m`}${sleepSeconds > 1800 ? ' (含保活)' : ''}`
                        : `${sleepSeconds >= 3600 ? `${sleepSeconds / 3600}h` : `${Math.round(sleepSeconds / 60)}m`} idle`}
                </span>
              </div>

              {schedEnabled && (
                <div className="flex items-center justify-between">
                  <span className="text-muted">{isZh ? '定时开服' : 'Scheduled Wake'}</span>
                  <span className="font-mono text-brand font-medium">
                    {schedTime} {tzCode} ({schedRepeat})
                  </span>
                </div>
              )}
            </div>

            {/* Blocking Reasons Checklist */}
            {blockingReasons.length > 0 && (
              <div
                data-testid="ep-submit-blockers"
                className="rounded-xl border border-danger/35 bg-danger-soft/35 p-3 space-y-1 text-xs text-danger"
              >
                <div className="font-semibold">
                  {isZh ? '请先处理以下项目后提交：' : 'Resolve before creating:'}
                </div>
                <ul className="list-disc pl-4 space-y-0.5 text-[11.5px]">
                  {blockingReasons.map((reason, idx) => (
                    <li key={idx}>{reason}</li>
                  ))}
                </ul>
              </div>
            )}

            {/* Dual Action CTAs */}
            <div className="space-y-2 pt-1">
              <Button
                variant="primary"
                data-testid="ep-create-wake-submit"
                disabled={!canSubmit || isAccountInactive}
                onClick={() => void handleSubmit('create_and_wake')}
                className="w-full h-10"
              >
                <Play className="h-4 w-4" weight="fill" />
                <span>
                  {creatingMode === 'create_and_wake'
                    ? isZh
                      ? '正在创建并派发抢卡…'
                      : 'Creating & Starting Hunt…'
                    : isZh
                      ? '创建并立即抢卡启动'
                      : 'Create & Hunt GPU Now'}
                </span>
              </Button>

              <Button
                variant="secondary"
                data-testid="ep-create-submit"
                disabled={!canSubmit}
                onClick={() => void handleSubmit('create_only')}
                className="w-full h-9"
              >
                <Lightning className="h-3.5 w-3.5 text-brand" />
                <span>
                  {creatingMode === 'create_only'
                    ? isZh
                      ? '正在创建端点…'
                      : 'Creating…'
                    : isZh
                      ? '创建端点 (休眠 0 CU)'
                      : 'Create Endpoint (0 CU)'}
                </span>
                <ArrowRight className="h-3.5 w-3.5" />
              </Button>

              <p className="text-[11px] text-center text-muted leading-snug">
                {isZh
                  ? '「立即抢卡启动」为异步非阻塞派发，提交后将自动打开实时抢卡日志流。'
                  : 'Hunt Now dispatches asynchronously and opens live hunting & deploy logs immediately.'}
              </p>
            </div>
          </Card>

          <div className="rounded-xl border border-hairline bg-canvas/70 px-3.5 py-2.5 text-[11.5px] text-muted flex items-start gap-2">
            <PencilSimple className="h-3.5 w-3.5 text-brand shrink-0 mt-0.5" />
            <span>
              {isZh
                ? '创建后可随时在「我的端点」中热修改休眠时长、日 CU 上限与定时计划；休眠态可调整抢卡阶梯与量化参数。'
                : 'After creation, hot-edit sleep TTL, daily CU cap, and schedule anytime; edit GPU ladder when sleeping.'}
            </span>
          </div>
        </div>
      </div>
    </div>
  );
};

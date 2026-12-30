import {
  CaretDown,
  CircleNotch,
  Clock,
  Globe,
  LinkBreak,
  MoonStars,
  Play,
  SlidersHorizontal,
  WarningCircle,
  X,
} from '@phosphor-icons/react';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import type {
  AcceleratorPreflightItem,
  AcceleratorTierSpec,
  AccountRecord,
  ApiClient,
  KvCacheType,
  LlamaCppEngineConfig,
  ModelEndpointRecord,
  ProviderInfo,
  StudioScheduleBehavior,
  StudioScheduleRepeat,
  StudioScheduleTimezone,
} from '../../lib/api';
import {
  buildDynamicDailyCuPresets,
  formatLadderCoverageForCu,
  getLadderRateRange,
  isValidHfModelId,
  resolveBillingUnit,
  sanitizeHfModelInput,
} from '../../lib/billing';
import {
  formatEndpointPauseReason,
  formatEndpointState,
  type Locale,
} from '../../lib/i18n';
import { useFocusTrap } from '../../lib/useFocusTrap';
import { AdoptColabSessionModal } from '../AdoptColabSessionModal';
import { ENDPOINT_HUNTING_TEMPLATES, HuntingLadderEditor } from '../HuntingLadderEditor';
import { Badge, Button } from '../ui/primitives';
import { EndpointLiveLogsPanel } from './EndpointLiveLogsPanel';
import {
  SCHEDULE_TZ_OPTIONS,
  UNIFIED_IDLE_SLEEP_OPTIONS,
  defaultTomorrowDate,
  endpointToSleepOption,
  endpointTone,
  formatLiveClockInTz,
  getEffectiveMaxModelLen,
  isOnceScheduleInFuture,
  parseKvCacheType,
  sleepOptionToLifecycle,
  type EngineKind,
} from './endpointHelpers';

interface EndpointRuntimeDrawerProps {
  open: boolean;
  endpoint: ModelEndpointRecord | null;
  initialSection?: 'status' | 'edit';
  onClose: () => void;
  client: ApiClient;
  locale: Locale;
  hasAdminScope: boolean;
  isAdmin: boolean;
  accounts: AccountRecord[];
  providers: ProviderInfo[];
  onNotify: (tone: 'ok' | 'danger', msg: string) => void;
  onRefresh: () => Promise<void>;
  onEndpointUpdated?: (updated: ModelEndpointRecord) => void;
}

export const EndpointRuntimeDrawer: React.FC<EndpointRuntimeDrawerProps> = ({
  open,
  endpoint,
  initialSection = 'status',
  onClose,
  client,
  locale,
  hasAdminScope,
  isAdmin,
  accounts,
  providers,
  onNotify,
  onRefresh,
  onEndpointUpdated,
}) => {
  const isZh = locale === 'zh';
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const editSectionRef = useRef<HTMLDivElement | null>(null);

  // Edit form state
  const [editSleepSeconds, setEditSleepSeconds] = useState(1800);
  const [editMaxDailyCu, setEditMaxDailyCu] = useState(50);
  const [editEngine, setEditEngine] = useState<EngineKind>('auto');
  const [editModelName, setEditModelName] = useState('');
  const [editModelFile, setEditModelFile] = useState('');
  const [editModelRevision, setEditModelRevision] = useState('');
  const [editQuantization, setEditQuantization] = useState('auto');
  const [editFallbackTiers, setEditFallbackTiers] = useState<AcceleratorTierSpec[]>([]);
  const [editHuntEnabled, setEditHuntEnabled] = useState(true);
  const [editHuntMaxSeconds, setEditHuntMaxSeconds] = useState(3600);
  const [editInterTierCooldown, setEditInterTierCooldown] = useState(15);
  const [editRoundBackoff, setEditRoundBackoff] = useState<number[]>([90, 180, 300, 600]);
  const [editMaxModelLen, setEditMaxModelLen] = useState('');
  const [editNGpuLayers, setEditNGpuLayers] = useState(-1);
  const [editParallelSlots, setEditParallelSlots] = useState(2);
  const [editKvCacheType, setEditKvCacheType] = useState<KvCacheType>('f16');
  const [editFlashAttn, setEditFlashAttn] = useState(true);
  const [editAllowRiskyDeploy, setEditAllowRiskyDeploy] = useState(false);

  // Schedule state
  const [schedEnabled, setSchedEnabled] = useState(false);
  const [schedTz, setSchedTz] = useState<StudioScheduleTimezone>('Asia/Singapore');
  const [schedRepeat, setSchedRepeat] = useState<StudioScheduleRepeat>('daily');
  const [schedTime, setSchedTime] = useState('07:30');
  const [schedDate, setSchedDate] = useState(() => defaultTomorrowDate('Asia/Singapore'));
  const [schedBehavior, setSchedBehavior] = useState<StudioScheduleBehavior>('hunt');
  const [liveClock, setLiveClock] = useState(() => formatLiveClockInTz('Asia/Singapore'));
  const userPickedSchedDateRef = useRef(false);

  // Optional live preflight compatibility map while editing a sleeping endpoint
  const [editCompatMap, setEditCompatMap] = useState<Record<string, AcceleratorPreflightItem>>({});
  const editPreflightSeqRef = useRef(0);

  // Action busy flags
  const [saving, setSaving] = useState(false);
  const [powerBusy, setPowerBusy] = useState(false);
  const [recoveryBusy, setRecoveryBusy] = useState(false);
  const [adoptModalOpen, setAdoptModalOpen] = useState(false);
  const [confirmDetach, setConfirmDetach] = useState(false);

  useFocusTrap(dialogRef, open && Boolean(endpoint) && !adoptModalOpen);

  // Hydrate when drawer opens for an endpoint
  useEffect(() => {
    if (!open || !endpoint) return;
    setEditSleepSeconds(endpointToSleepOption(endpoint));
    setEditMaxDailyCu(endpoint.max_daily_cu);
    setEditEngine(endpoint.engine ?? 'auto');
    setEditModelName(endpoint.model_name);
    setEditModelFile(endpoint.model_file ?? '');
    setEditModelRevision(endpoint.model_revision ?? '');
    setEditQuantization(endpoint.quantization);
    setEditFallbackTiers(
      endpoint.accelerator_fallback && endpoint.accelerator_fallback.length > 0
        ? endpoint.accelerator_fallback.map((t) => ({ ...t }))
        : [{ accelerator: endpoint.accelerator || 'L4', high_mem: false }]
    );
    setEditHuntEnabled(Boolean(endpoint.hunting_config?.enabled));
    setEditHuntMaxSeconds(endpoint.hunting_config?.max_duration_seconds ?? 3600);
    setEditInterTierCooldown(
      Math.max(10, endpoint.hunting_config?.inter_tier_cooldown_seconds ?? 15)
    );
    setEditRoundBackoff(
      endpoint.hunting_config?.round_backoff_seconds &&
        endpoint.hunting_config.round_backoff_seconds.length > 0
        ? endpoint.hunting_config.round_backoff_seconds.map((v) => Math.max(60, v))
        : [90, 180, 300, 600]
    );
    setConfirmDetach(false);
    setEditMaxModelLen(endpoint.max_model_len ? String(endpoint.max_model_len) : '');
    const cfg = (endpoint.engine_config ?? {}) as LlamaCppEngineConfig;
    setEditNGpuLayers(typeof cfg.n_gpu_layers === 'number' ? cfg.n_gpu_layers : -1);
    setEditParallelSlots(typeof cfg.parallel_slots === 'number' ? cfg.parallel_slots : 2);
    setEditKvCacheType(parseKvCacheType(cfg.kv_cache_type) ?? 'f16');
    setEditFlashAttn(typeof cfg.flash_attn === 'boolean' ? cfg.flash_attn : true);
    setEditAllowRiskyDeploy(false);

    const sc = endpoint.schedule_config;
    const hydratedTz = sc?.timezone ?? 'Asia/Singapore';
    setSchedEnabled(Boolean(sc?.enabled));
    setSchedTz(hydratedTz);
    setSchedRepeat(sc?.repeat ?? 'daily');
    setSchedTime(sc?.time_hhmm ?? '07:30');
    setSchedDate(sc?.once_date || defaultTomorrowDate(hydratedTz));
    setSchedBehavior(sc?.behavior ?? 'hunt');
    userPickedSchedDateRef.current = Boolean(sc?.once_date);

    if (initialSection === 'edit') {
      window.setTimeout(() => {
        editSectionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }, 60);
    }
  }, [open, endpoint?.id, initialSection]);

  // Live timezone clock
  useEffect(() => {
    if (!open || !schedEnabled) return;
    setLiveClock(formatLiveClockInTz(schedTz));
    const timer = window.setInterval(() => setLiveClock(formatLiveClockInTz(schedTz)), 1000);
    return () => window.clearInterval(timer);
  }, [open, schedEnabled, schedTz]);

  // Close on Escape (only when nested Adopt modal is not active)
  useEffect(() => {
    if (!open || adoptModalOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !saving && !powerBusy && !recoveryBusy) onClose();
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [open, adoptModalOpen, saving, powerBusy, recoveryBusy, onClose]);

  const backingAccount = useMemo(
    () => (endpoint ? accounts.find((a) => a.id === endpoint.account_id) ?? null : null),
    [accounts, endpoint]
  );
  const backingProvider = useMemo(
    () =>
      backingAccount ? providers.find((p) => p.name === backingAccount.provider) ?? null : null,
    [backingAccount, providers]
  );
  const availableGpus = useMemo(() => {
    const raw = backingProvider?.accelerators?.length
      ? backingProvider.accelerators
      : ['G4', 'H100', 'A100', 'L4', 'T4'];
    return Array.from(new Set(raw.map((g) => g.toUpperCase()).filter((g) => g !== 'CPU')));
  }, [backingProvider]);
  const supportsHighMem = Boolean(
    backingProvider?.supports_high_mem || backingAccount?.provider === 'colab'
  );
  const billingUnit = backingAccount ? resolveBillingUnit(backingAccount, providers) : 'CU';
  const isBackingAccountFrozen = backingAccount?.status === 'frozen';
  const isBackingAccountInactive = Boolean(backingAccount && backingAccount.status !== 'active');

  // Run lightweight single-probe preflight when sleeping using stable primitive deps only
  const endpointId = endpoint?.id ?? null;
  const endpointCapability = endpoint?.capability ?? null;
  const endpointPrimaryAcc = endpoint?.accelerator ?? 'L4';
  const isSleeping = endpoint?.state === 'sleeping';
  const isEditLlama =
    editEngine === 'llamacpp' || editModelFile.trim().toLowerCase().endsWith('.gguf');
  const editPrimaryGpu = editFallbackTiers[0]?.accelerator.toUpperCase() || endpointPrimaryAcc;
  const availKey = availableGpus.join(',');

  useEffect(() => {
    const seq = ++editPreflightSeqRef.current;
    setEditCompatMap({});
    if (!open || !endpointId || !isSleeping || !endpointCapability || endpointCapability === 'image') {
      return () => {
        editPreflightSeqRef.current += 1;
      };
    }
    const cleaned = sanitizeHfModelInput(editModelName);
    if (!isValidHfModelId(cleaned)) {
      return () => {
        editPreflightSeqRef.current += 1;
      };
    }
    const parsedLen = editMaxModelLen.trim() ? Number(editMaxModelLen.trim()) : null;
    const timer = window.setTimeout(() => {
      void client
        .preflightEndpoint({
          model_name: cleaned,
          model_file: editModelFile.trim() || null,
          model_revision: editModelRevision.trim() || null,
          capability: endpointCapability as 'llm' | 'embedding' | 'rerank',
          accelerator: editPrimaryGpu,
          candidate_accelerators: availKey ? availKey.split(',') : [editPrimaryGpu],
          quantization: isEditLlama ? 'auto' : editQuantization,
          engine: editEngine,
          max_model_len:
            parsedLen !== null && Number.isFinite(parsedLen) && parsedLen >= 512
              ? Math.trunc(parsedLen)
              : null,
          engine_config: isEditLlama
            ? {
                n_gpu_layers: editNGpuLayers,
                parallel_slots: editParallelSlots,
                kv_cache_type: editKvCacheType,
                flash_attn: editFlashAttn,
              }
            : null,
          fetch_hf: true,
        })
        .then((res) => {
          if (editPreflightSeqRef.current !== seq) return;
          const map: Record<string, AcceleratorPreflightItem> = {};
          for (const item of res.accelerator_matrix ?? []) {
            map[item.accelerator.toUpperCase()] = item;
          }
          setEditCompatMap(map);
        })
        .catch(() => {
          if (editPreflightSeqRef.current === seq) {
            setEditCompatMap({});
          }
        });
    }, 550);
    return () => {
      window.clearTimeout(timer);
      editPreflightSeqRef.current += 1;
    };
  }, [
    open,
    endpointId,
    endpointCapability,
    isSleeping,
    editModelName,
    editModelFile,
    editModelRevision,
    editPrimaryGpu,
    availKey,
    editQuantization,
    editEngine,
    editMaxModelLen,
    isEditLlama,
    editNGpuLayers,
    editParallelSlots,
    editKvCacheType,
    editFlashAttn,
    client,
  ]);

  if (!open || !endpoint || typeof document === 'undefined') {
    return null;
  }

  const curState = endpoint.state;
  const effectiveCtx = getEffectiveMaxModelLen(endpoint);
  const isCtxClamped =
    effectiveCtx !== null &&
    endpoint.max_model_len != null &&
    effectiveCtx < endpoint.max_model_len;

  const matrixRateOverrides: Record<string, number | null> = {};
  for (const [k, item] of Object.entries(editCompatMap)) {
    matrixRateOverrides[k] = item.cu_per_hour;
  }
  const ladderGpus =
    editFallbackTiers.length > 0
      ? editFallbackTiers.map((t) => t.accelerator.toUpperCase())
      : [endpoint.accelerator.toUpperCase()];
  const ladderRange = getLadderRateRange(ladderGpus, matrixRateOverrides);
  const dynamicCuChips =
    billingUnit === 'CU'
      ? buildDynamicDailyCuPresets(ladderGpus, locale, matrixRateOverrides)
      : [];
  const coverageText =
    billingUnit === 'CU'
      ? formatLadderCoverageForCu(editMaxDailyCu, ladderGpus, locale, matrixRateOverrides)
      : isZh
        ? `当前平台按 ${billingUnit} 计费，上限作为安全熔断参考值。`
        : `Platform bills in ${billingUnit}; cap serves as an estimated safety guardrail.`;
  const isLowBudgetWarn = Boolean(
    billingUnit === 'CU' &&
      ladderRange &&
      ladderRange.complete &&
      Number.isFinite(editMaxDailyCu) &&
      editMaxDailyCu < ladderRange.maxRate
  );
  const tzCode = SCHEDULE_TZ_OPTIONS.find((o) => o.tz === schedTz)?.code ?? 'SGT';
  const hasCustomSleepValue =
    editSleepSeconds !== 0 &&
    !UNIFIED_IDLE_SLEEP_OPTIONS.some((o) => o.seconds === editSleepSeconds);

  // Detect dirty sections accurately so unrelated edits never reset schedule triggers or re-validate unchanged runtime config
  const sleepChanged = editSleepSeconds !== endpointToSleepOption(endpoint);
  const cuChanged = Math.abs(Number(editMaxDailyCu) - endpoint.max_daily_cu) > 1e-6;
  const prevSc = endpoint.schedule_config;
  const scheduleChanged =
    schedEnabled !== Boolean(prevSc?.enabled) ||
    (schedEnabled &&
      (schedTz !== (prevSc?.timezone ?? 'Asia/Singapore') ||
        schedRepeat !== (prevSc?.repeat ?? 'daily') ||
        (schedTime || '07:30') !== (prevSc?.time_hhmm ?? '07:30') ||
        (schedRepeat === 'once' ? schedDate : null) !== (prevSc?.once_date ?? null) ||
        schedBehavior !== (prevSc?.behavior ?? 'hunt')));

  const normalizedEditTiers = editFallbackTiers.map((t) => ({
    accelerator: t.accelerator.toUpperCase(),
    high_mem: supportsHighMem ? t.high_mem : false,
  }));
  const persistedTiers =
    endpoint.accelerator_fallback && endpoint.accelerator_fallback.length > 0
      ? endpoint.accelerator_fallback.map((t) => ({
          accelerator: t.accelerator.toUpperCase(),
          high_mem: supportsHighMem ? Boolean(t.high_mem) : false,
        }))
      : [{ accelerator: (endpoint.accelerator || 'L4').toUpperCase(), high_mem: false }];
  const tiersChanged = JSON.stringify(normalizedEditTiers) !== JSON.stringify(persistedTiers);

  const normalizedHuntCfg = {
    enabled: editHuntEnabled,
    inter_tier_cooldown_seconds: Math.max(10, Math.min(120, Math.round(editInterTierCooldown) || 15)),
    round_backoff_seconds:
      editRoundBackoff.length > 0
        ? editRoundBackoff.map((v) => Math.max(60, Math.min(3600, Math.round(v) || 90)))
        : [90, 180, 300, 600],
    max_duration_seconds: editHuntMaxSeconds,
  };
  const persistedHuntCfg = {
    enabled: Boolean(endpoint.hunting_config?.enabled),
    inter_tier_cooldown_seconds: endpoint.hunting_config?.inter_tier_cooldown_seconds ?? 5,
    round_backoff_seconds:
      endpoint.hunting_config?.round_backoff_seconds &&
      endpoint.hunting_config.round_backoff_seconds.length > 0
        ? endpoint.hunting_config.round_backoff_seconds
        : [60, 120, 180],
    max_duration_seconds: endpoint.hunting_config?.max_duration_seconds ?? 3600,
  };
  const huntingChanged = JSON.stringify(normalizedHuntCfg) !== JSON.stringify(persistedHuntCfg);

  const cleanedEditModel = sanitizeHfModelInput(editModelName);
  const trimmedEditFile = editModelFile.trim() || null;
  const trimmedEditRev = editModelRevision.trim() || null;
  const parsedEditMaxLen = editMaxModelLen.trim() ? Number(editMaxModelLen.trim()) : null;
  const prevCfgObj = (endpoint.engine_config ?? {}) as LlamaCppEngineConfig;
  const llamaCfgChanged =
    isEditLlama &&
    (editNGpuLayers !== (typeof prevCfgObj.n_gpu_layers === 'number' ? prevCfgObj.n_gpu_layers : -1) ||
      editParallelSlots !==
        (typeof prevCfgObj.parallel_slots === 'number' ? prevCfgObj.parallel_slots : 2) ||
      editKvCacheType !== (parseKvCacheType(prevCfgObj.kv_cache_type) ?? 'f16') ||
      editFlashAttn !==
        (typeof prevCfgObj.flash_attn === 'boolean' ? prevCfgObj.flash_attn : true));
  const runtimeFieldsChanged =
    isSleeping &&
    (editEngine !== (endpoint.engine ?? 'auto') ||
      (cleanedEditModel !== '' && cleanedEditModel !== endpoint.model_name) ||
      trimmedEditFile !== (endpoint.model_file ?? null) ||
      trimmedEditRev !== (endpoint.model_revision ?? null) ||
      (!isEditLlama && editQuantization !== endpoint.quantization) ||
      llamaCfgChanged ||
      tiersChanged ||
      huntingChanged ||
      parsedEditMaxLen !== (endpoint.max_model_len ?? null));

  const hasUnsavedChanges = sleepChanged || cuChanged || scheduleChanged || runtimeFieldsChanged;

  const handleWake = async () => {
    setPowerBusy(true);
    try {
      const updated = await client.wakeEndpoint(endpoint.id, { wait: false });
      onEndpointUpdated?.(updated);
      onNotify(
        'ok',
        updated.state === 'hunting'
          ? isZh
            ? `端点 ${endpoint.id} 已进入后台蹲卡（0 CU）`
            : `Endpoint ${endpoint.id} is hunting in background (0 CU).`
          : isZh
            ? `已派发抢卡与启动任务（${endpoint.id}），下方实时日志将持续更新`
            : `Wake dispatched for ${endpoint.id}. Watch live logs below.`
      );
      await onRefresh();
    } catch (err) {
      await onRefresh();
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setPowerBusy(false);
    }
  };

  const handleSleep = async (detachOnly = false) => {
    setPowerBusy(true);
    setConfirmDetach(false);
    try {
      const updated = await client.sleepEndpoint(endpoint.id, { detachOnly });
      onEndpointUpdated?.(updated);
      onNotify(
        'ok',
        detachOnly
          ? isZh
            ? `已停止远端推理进程并解绑 ${endpoint.id}（浏览器 Colab 卡已保留，请记得手动断开）`
            : `Detached ${endpoint.id} without terminating the browser Colab VM.`
          : curState === 'hunting'
            ? isZh
              ? `已取消 ${endpoint.id} 后台蹲卡（0 CU）`
              : `Cancelled GPU hunt for ${endpoint.id} (0 CU).`
            : curState === 'warming'
              ? isZh
                ? `已中止 ${endpoint.id} 启动并释放（0 CU）`
                : `Aborted wake for ${endpoint.id} (0 CU).`
              : isZh
                ? `端点 ${endpoint.id} 已休眠释放（0 CU）`
                : `Endpoint ${endpoint.id} slept (0 CU).`
      );
      await onRefresh();
    } catch (err) {
      await onRefresh();
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setPowerBusy(false);
    }
  };

  const handleAdoptBrowserSession = async (remoteEndpointId: string) => {
    const updated = await client.adoptEndpoint(endpoint.id, remoteEndpointId, { wait: false });
    onEndpointUpdated?.(updated);
    onNotify(
      'ok',
      isZh
        ? `已接管浏览器会话 (${remoteEndpointId})，正在部署 Worker，请查看下方实时日志`
        : `Adopted browser session (${remoteEndpointId}); deploying worker — watch live logs below.`
    );
    await onRefresh();
  };

  const handleAcknowledgeStopped = async () => {
    setRecoveryBusy(true);
    try {
      const updated = await client.acknowledgeEndpointStopped(
        endpoint.id,
        'Confirmed absent in provider console from Endpoints drawer'
      );
      onEndpointUpdated?.(updated);
      await onRefresh();
      onNotify(
        'ok',
        isZh
          ? `已确认远端无残留实例，端点 ${endpoint.id} 已恢复为休眠 (0 CU)`
          : `Confirmed stopped — ${endpoint.id} restored to sleeping (0 CU).`
      );
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setRecoveryBusy(false);
    }
  };

  const handleUnfreezeBackingAccount = async () => {
    if (!backingAccount) return;
    setRecoveryBusy(true);
    try {
      await client.unfreezeAccount(backingAccount.id);
      await onRefresh();
      onNotify(
        'ok',
        isZh
          ? `账号 ${backingAccount.id} 已解冻恢复，可重新抢卡`
          : `Account ${backingAccount.id} unfrozen and ready.`
      );
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setRecoveryBusy(false);
    }
  };

  const handleSave = async () => {
    if (powerBusy || recoveryBusy) return;
    if (!Number.isFinite(editMaxDailyCu) || editMaxDailyCu < 0.5 || editMaxDailyCu > 1000) {
      onNotify('danger', isZh ? '每日 CU 上限必须在 0.5–1000 之间' : 'Daily CU cap must be 0.5–1000.');
      return;
    }
    if (scheduleChanged && schedEnabled && schedRepeat === 'once') {
      if (!schedDate) {
        onNotify('danger', isZh ? '单次定时开服请选择预约日期' : 'Pick a date for one-time schedule.');
        return;
      }
      if (!isOnceScheduleInFuture(schedDate, schedTime || '07:30', schedTz)) {
        onNotify(
          'danger',
          isZh
            ? `单次预约时间必须在 ${tzCode} 当前时间之后`
            : `One-time schedule must be in the future (${tzCode}).`
        );
        return;
      }
    }
    if (schedEnabled && schedBehavior === 'hunt' && !editHuntEnabled) {
      onNotify(
        'danger',
        isZh
          ? '定时开服选择了「0 CU 后台蹲卡」，请先启用「缺卡自动蹲卡」或将缺卡策略改为单轮尝试'
          : 'Scheduled hunting requires Background Hunting to be enabled (or switch to single attempt).'
      );
      return;
    }
    if (isSleeping && endpoint.capability !== 'image' && !isValidHfModelId(cleanedEditModel)) {
      onNotify(
        'danger',
        isZh ? '模型 ID 必须为合法的 org/repo 格式' : 'Model ID must be a valid org/repo format.'
      );
      return;
    }
    if (isSleeping && editFallbackTiers.length === 0) {
      onNotify('danger', isZh ? '请至少保留 1 个显卡抢卡档位' : 'Keep at least 1 GPU tier.');
      return;
    }

    setSaving(true);
    try {
      const payload: Parameters<ApiClient['updateEndpoint']>[1] = {};
      if (sleepChanged) {
        const lifecycle = sleepOptionToLifecycle(editSleepSeconds);
        payload.lifecycle_mode = lifecycle.lifecycle_mode;
        payload.idle_ttl_seconds = lifecycle.idle_ttl_seconds;
        payload.max_session_seconds = lifecycle.max_session_seconds;
      }
      if (cuChanged) {
        payload.max_daily_cu = Number(editMaxDailyCu);
      }
      if (scheduleChanged) {
        payload.schedule_config = {
          enabled: schedEnabled,
          timezone: schedTz,
          repeat: schedRepeat,
          time_hhmm: schedTime || '07:30',
          once_date: schedRepeat === 'once' ? schedDate : null,
          behavior: schedBehavior,
        };
      }

      if (isSleeping) {
        if (editEngine !== (endpoint.engine ?? 'auto')) {
          payload.engine = editEngine;
        }
        if (cleanedEditModel && cleanedEditModel !== endpoint.model_name) {
          payload.model_name = cleanedEditModel;
        }
        if (trimmedEditFile !== (endpoint.model_file ?? null)) {
          payload.model_file = trimmedEditFile;
        }
        if (trimmedEditRev !== (endpoint.model_revision ?? null)) {
          payload.model_revision = trimmedEditRev;
        }
        if (!isEditLlama && editQuantization !== endpoint.quantization) {
          payload.quantization = editQuantization;
        }
        if (llamaCfgChanged) {
          payload.engine_config = {
            n_gpu_layers: editNGpuLayers,
            parallel_slots: editParallelSlots,
            batch_size: typeof prevCfgObj.batch_size === 'number' ? prevCfgObj.batch_size : 512,
            ubatch_size: typeof prevCfgObj.ubatch_size === 'number' ? prevCfgObj.ubatch_size : 256,
            kv_cache_type: editKvCacheType,
            flash_attn: editFlashAttn,
          };
        }
        if (tiersChanged) {
          payload.accelerator = normalizedEditTiers[0].accelerator;
          payload.accelerator_fallback = normalizedEditTiers;
        }
        if (huntingChanged) {
          payload.hunting_config = normalizedHuntCfg;
        }
        if (parsedEditMaxLen !== (endpoint.max_model_len ?? null)) {
          payload.max_model_len =
            parsedEditMaxLen !== null && Number.isFinite(parsedEditMaxLen) && parsedEditMaxLen >= 512
              ? Math.trunc(parsedEditMaxLen)
              : null;
        }
        if (editAllowRiskyDeploy) {
          payload.allow_risky_deploy = true;
        }
      }

      if (Object.keys(payload).length === 0) {
        onClose();
        return;
      }

      const updated = await client.updateEndpoint(endpoint.id, payload);
      onEndpointUpdated?.(updated);
      await onRefresh();
      onNotify(
        'ok',
        isZh ? `端点 ${updated.id} 配置已更新` : `Updated endpoint ${updated.id}`
      );
      onClose();
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  return createPortal(
    <div
      className="fixed inset-0 z-50 flex justify-end bg-black/55 backdrop-blur-xs"
      data-testid="ep-edit-modal"
      onClick={() => !saving && !powerBusy && !recoveryBusy && onClose()}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-label={isZh ? `端点运行管理 · ${endpoint.id}` : `Endpoint Operations · ${endpoint.id}`}
        className="w-full max-w-[540px] h-full bg-surface border-l border-hairline shadow-2xl flex flex-col animate-drawer-in"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-start justify-between gap-3 px-5 py-4 border-b border-hairline shrink-0">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <SlidersHorizontal className="h-4 w-4 text-brand shrink-0" />
              <h2 className="text-sm font-semibold text-ink font-mono truncate">
                {endpoint.id}
              </h2>
              <Badge tone={endpointTone(curState)} mono={false}>
                {formatEndpointState(curState, locale)}
              </Badge>
            </div>
            <p className="mt-0.5 font-mono text-[11.5px] text-muted truncate">
              {endpoint.model_name}
              {endpoint.model_file ? ` / ${endpoint.model_file.split('/').pop()}` : ''}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label={isZh ? '关闭管理抽屉' : 'Close drawer'}
            className="rounded-lg p-1.5 text-muted hover:bg-subtle hover:text-ink cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Scrollable Body */}
        <div className="flex-1 overflow-y-auto px-5 py-4 space-y-4">
          {/* LIVE STATUS, POWER & RECOVERY CARD */}
          <div className="rounded-xl border border-hairline bg-canvas p-3.5 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="font-mono text-xs font-semibold text-ink">
                  {endpoint.active_accelerator || endpoint.accelerator}
                  {endpoint.active_high_mem ? ' (High-RAM)' : ''}
                </span>
                {endpoint.adopted_external && (
                  <Badge tone="brand" mono={false}>
                    {isZh ? '外部接管' : 'Adopted'}
                  </Badge>
                )}
                {effectiveCtx != null && (
                  <Badge tone={isCtxClamped ? 'brand' : 'neutral'}>
                    {isCtxClamped
                      ? `ctx ${endpoint.max_model_len} → ${effectiveCtx}`
                      : `ctx ${effectiveCtx}`}
                  </Badge>
                )}
                {endpoint.lifecycle_mode === 'always_on' &&
                  endpoint.keep_warm_active &&
                  (endpoint.rewake_attempts ?? 0) > 0 &&
                  curState !== 'warm' && (
                    <Badge tone="warn" mono={false}>
                      {isZh
                        ? `常驻自愈重试 (${endpoint.rewake_attempts}/3)`
                        : `Self-healing (${endpoint.rewake_attempts}/3)`}
                    </Badge>
                  )}
                {endpoint.health_failures > 0 && (
                  <Badge tone="danger" mono={false}>
                    {isZh ? `失败 ${endpoint.health_failures} 次` : `${endpoint.health_failures} failures`}
                  </Badge>
                )}
              </div>
              <span className="font-mono text-xs text-muted tabular">
                {endpoint.daily_estimated_cu.toFixed(2)} / {endpoint.max_daily_cu.toFixed(1)} CU
              </span>
            </div>

            {(endpoint.hunting_status_detail || endpoint.pause_reason || endpoint.last_error) && (
              <p className="text-xs text-secondary leading-relaxed">
                {curState === 'hunting' && endpoint.hunting_status_detail
                  ? endpoint.hunting_status_detail
                  : endpoint.pause_reason
                    ? formatEndpointPauseReason(endpoint.pause_reason, locale)
                    : endpoint.last_error}
              </p>
            )}

            {/* Fail-Closed Recovery Banner */}
            {(curState === 'error' || curState === 'stopping' || isBackingAccountFrozen) && (() => {
              const hasRetainedBinding = Boolean(
                endpoint.provider_runtime_id || endpoint.session_name
              );
              const isDetachPreservedError =
                curState === 'error' &&
                hasRetainedBinding &&
                Boolean(
                  endpoint.last_error?.startsWith('DETACH_FAILED') ||
                    endpoint.last_error?.startsWith('DETACH_ALIAS_FAILED') ||
                    endpoint.last_error?.startsWith('adopt_rollback_incomplete')
                );
              const canRetryDetach =
                curState === 'error' &&
                hasRetainedBinding &&
                backingAccount?.provider === 'colab' &&
                (isDetachPreservedError || Boolean(endpoint.adopted_external));
              return (
              <div
                data-testid="ep-recovery-banner"
                className="rounded-lg border border-danger/40 bg-danger-soft/65 p-2.5 space-y-2 text-xs text-danger"
              >
                <div className="font-semibold">
                  {isDetachPreservedError
                    ? isZh
                      ? '仅解绑未完成（已保留绑定，未关闭浏览器卡）'
                      : 'Detach Incomplete (Binding Retained · Browser VM Preserved)'
                    : isZh
                      ? '需要核查恢复（安全防漏计费保护）'
                      : 'Recovery Required (Fail-Closed Guard)'}
                </div>
                <p className="text-[11.5px] leading-relaxed text-danger/90">
                  {isDetachPreservedError
                    ? isZh
                      ? '后台不会自动关闭你的浏览器 Colab 卡。你可以点击下方「重试仅解绑保留卡」，或「强制停机释放 (0 CU)」；若已在浏览器手动断开，点「确认已停机并恢复」。'
                      : 'GPU.Boats will not auto-terminate your browser Colab VM. Retry Detach Only, Force Stop & Release (0 CU), or Confirm Stopped if you already disconnected it in Colab.'
                    : isZh
                      ? '请确认算力平台控制台无运行中的遗留实例后，点击下方按钮恢复端点休眠态或解冻算力账号。'
                      : 'After confirming no running session remains in the provider console, restore sleeping state and/or unfreeze the account below.'}
                </p>
                {isAdmin ? (
                  <div className="flex flex-wrap items-center gap-2 pt-0.5">
                    {canRetryDetach && (
                      <Button
                        variant="secondary"
                        size="sm"
                        data-testid="ep-retry-detach-btn"
                        disabled={recoveryBusy || powerBusy || saving}
                        onClick={() => void handleSleep(true)}
                      >
                        {powerBusy ? (
                          <CircleNotch className="h-3.5 w-3.5 animate-spin" />
                        ) : (
                          <LinkBreak className="h-3.5 w-3.5" />
                        )}
                        {isZh ? '重试仅解绑保留卡' : 'Retry Detach Only'}
                      </Button>
                    )}
                    {curState === 'error' && hasRetainedBinding && (
                      <Button
                        variant="secondary"
                        size="sm"
                        data-testid="ep-force-sleep-btn"
                        disabled={recoveryBusy || powerBusy || saving}
                        onClick={() => void handleSleep(false)}
                      >
                        {powerBusy ? (
                          <CircleNotch className="h-3.5 w-3.5 animate-spin" />
                        ) : (
                          <MoonStars className="h-3.5 w-3.5" />
                        )}
                        {isZh ? '强制停机释放 (0 CU)' : 'Force Stop & Release (0 CU)'}
                      </Button>
                    )}
                    {(curState === 'error' || curState === 'stopping') && (
                      <Button
                        variant="secondary"
                        size="sm"
                        data-testid="ep-ack-stopped-btn"
                        disabled={recoveryBusy || powerBusy || saving}
                        onClick={() => void handleAcknowledgeStopped()}
                      >
                        {recoveryBusy ? <CircleNotch className="h-3.5 w-3.5 animate-spin" /> : null}
                        {isZh ? '确认已停机并恢复' : 'Confirm Stopped & Recover'}
                      </Button>
                    )}
                    {isBackingAccountFrozen && backingAccount && (
                      <Button
                        variant="secondary"
                        size="sm"
                        data-testid="ep-unfreeze-acc-btn"
                        disabled={recoveryBusy || powerBusy || saving}
                        onClick={() => void handleUnfreezeBackingAccount()}
                      >
                        {recoveryBusy ? <CircleNotch className="h-3.5 w-3.5 animate-spin" /> : null}
                        {isZh
                          ? `解冻账号 (${backingAccount.id})`
                          : `Unfreeze Account (${backingAccount.id})`}
                      </Button>
                    )}
                  </div>
                ) : (
                  <p className="text-[11px] font-medium text-danger/85">
                    {isZh
                      ? '此恢复操作需要管理员 (admin) 权限，请联系管理员核查停机并解冻。'
                      : 'Recovery requires admin scope; ask an administrator to confirm stopped / unfreeze.'}
                  </p>
                )}
              </div>
              );
            })()}

            {(endpoint.pause_reason === 'anti_abuse_guard' ||
              endpoint.pause_reason === 'hunt_rate_limited') && (
              <div
                data-testid="ep-antiban-banner"
                className={`rounded-lg border p-2.5 space-y-1.5 text-xs ${
                  endpoint.pause_reason === 'anti_abuse_guard'
                    ? 'border-danger/45 bg-danger-soft/65 text-danger'
                    : 'border-warn/45 bg-warn/10 text-warn'
                }`}
              >
                <div className="font-semibold">
                  {endpoint.pause_reason === 'anti_abuse_guard'
                    ? isZh
                      ? '🚨 已触发反滥用防封熔断（同账号所有蹲卡已停止）'
                      : '🚨 Anti-Abuse Circuit Breaker Triggered (Account Halted)'
                    : isZh
                      ? '🛡️ 已触发账号级防封限频（10次/小时 · 40次/24小时）'
                      : '🛡️ Account Assign Rate Limit Reached (10/hr · 40/24h)'}
                </div>
                <p className="text-[11.5px] leading-relaxed opacity-90">
                  {isZh
                    ? '为保护付费 Colab 账号不被风控封禁，建议暂停 CLI 自动蹲卡，直接在浏览器连上 Colab GPU 后点下方「接管浏览器会话」（0 次 assign）。'
                    : 'To protect your Colab account, avoid rapid CLI retries and use "Adopt Browser Session" after connecting in the Colab web UI (0 assign calls).'}
                </p>
              </div>
            )}

            {/* Power Actions */}
            {hasUnsavedChanges && curState === 'sleeping' && (
              <p className="text-[11px] text-warn">
                {isZh
                  ? '检测到未保存配置修改：请先点击底部「保存更改」后再启动抢卡，避免按旧配置拉起。'
                  : 'Unsaved edits detected: click Save Changes below before waking so the new config takes effect.'}
              </p>
            )}
            <div className="flex flex-wrap items-center gap-2 pt-0.5">
              {curState !== 'warm' && curState !== 'hunting' && curState !== 'warming' && (
                <Button
                  variant="primary"
                  size="sm"
                  data-testid="ep-drawer-wake-btn"
                  disabled={
                    powerBusy ||
                    recoveryBusy ||
                    saving ||
                    hasUnsavedChanges ||
                    curState === 'draining' ||
                    curState === 'stopping' ||
                    curState === 'error' ||
                    isBackingAccountInactive
                  }
                  onClick={() => void handleWake()}
                >
                  {powerBusy ? (
                    <CircleNotch className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Play className="h-3.5 w-3.5" weight="fill" />
                  )}
                  {endpoint.hunting_config?.enabled
                    ? isZh
                      ? '按阶梯立即抢卡'
                      : 'Hunt GPU Now'
                    : isZh
                      ? '立即唤醒 GPU'
                      : 'Wake GPU'}
                </Button>
              )}

              {(curState === 'sleeping' ||
                curState === 'hunting' ||
                (curState === 'error' && !endpoint.provider_runtime_id)) &&
                hasAdminScope &&
                backingAccount?.provider === 'colab' && (
                  <Button
                    variant="secondary"
                    size="sm"
                    data-testid="ep-drawer-adopt-btn"
                    disabled={powerBusy || recoveryBusy || saving || isBackingAccountInactive}
                    onClick={() => setAdoptModalOpen(true)}
                  >
                    <Globe className="h-3.5 w-3.5 text-brand" />
                    {isZh ? '接管浏览器会话' : 'Adopt Browser Session'}
                  </Button>
                )}

              {(curState === 'warm' || curState === 'hunting' || curState === 'warming') &&
                hasAdminScope && (
                  <Button
                    variant="secondary"
                    size="sm"
                    data-testid="ep-drawer-sleep-btn"
                    disabled={powerBusy || saving || recoveryBusy}
                    onClick={() => void handleSleep(false)}
                  >
                    <MoonStars className="h-3.5 w-3.5" />
                    {curState === 'hunting'
                      ? isZh
                        ? '取消蹲卡 (0 CU)'
                        : 'Cancel Hunt (0 CU)'
                      : curState === 'warming'
                        ? isZh
                          ? '取消启动 (0 CU)'
                          : 'Abort Wake (0 CU)'
                        : endpoint.lifecycle_mode === 'always_on'
                          ? isZh
                            ? '暂停常驻 (0 CU)'
                            : 'Pause Always-On (0 CU)'
                          : isZh
                            ? '立即休眠释放 (0 CU)'
                            : 'Sleep & Release (0 CU)'}
                  </Button>
                )}

              {curState === 'warm' &&
                hasAdminScope &&
                backingAccount?.provider === 'colab' &&
                !confirmDetach && (
                  <Button
                    variant="ghost"
                    size="sm"
                    data-testid="ep-drawer-detach-btn"
                    disabled={powerBusy || saving || recoveryBusy}
                    onClick={() => setConfirmDetach(true)}
                  >
                    <LinkBreak className="h-3.5 w-3.5" />
                    {isZh ? '仅解绑保留卡' : 'Detach Only'}
                  </Button>
                )}
            </div>

            {confirmDetach && curState === 'warm' && (
              <div className="rounded-lg border border-warn/45 bg-warn/10 p-2.5 space-y-2 text-[11.5px] text-warn">
                <p>
                  {isZh
                    ? '仅停止远端推理进程并解绑 GPU.Boats，不会关闭 Colab 运行时；之后 Google 会继续按小时扣 CU，直到你在浏览器手动断开。确定仅解绑吗？'
                    : 'Stops only the GPU.Boats worker and keeps the Colab VM running (Colab will keep billing CU until you disconnect it manually). Continue?'}
                </p>
                <div className="flex items-center gap-2">
                  <Button
                    variant="secondary"
                    size="sm"
                    data-testid="ep-drawer-detach-confirm-btn"
                    disabled={powerBusy}
                    onClick={() => void handleSleep(true)}
                  >
                    {isZh ? '确认仅解绑 (保留卡)' : 'Confirm Detach'}
                  </Button>
                  <Button
                    variant="ghost"
                    size="sm"
                    disabled={powerBusy}
                    onClick={() => setConfirmDetach(false)}
                  >
                    {isZh ? '取消' : 'Cancel'}
                  </Button>
                </div>
              </div>
            )}
          </div>

          <AdoptColabSessionModal
            open={adoptModalOpen}
            onClose={() => setAdoptModalOpen(false)}
            client={client}
            locale={locale}
            accountId={endpoint.account_id}
            endpointId={endpoint.id}
            targetLabel={endpoint.name}
            onAdopt={handleAdoptBrowserSession}
          />

          {/* LIVE DEPLOY & HUNTING LOGS */}
          <EndpointLiveLogsPanel
            client={client}
            endpoint={endpoint}
            locale={locale}
            defaultOpen={
              initialSection === 'status' ||
              curState === 'hunting' ||
              curState === 'warming' ||
              curState === 'error'
            }
            onNotify={onNotify}
          />

          {/* HOT-EDITABLE LIFECYCLE, BUDGET & SCHEDULE */}
          <div ref={editSectionRef} className="space-y-4 pt-1">
            <div className="text-xs font-semibold text-ink border-b border-hairline pb-1.5">
              {isZh ? '休眠保卡、消耗护栏与定时计划（随时可热改）' : 'Sleep, Budget & Schedule (Hot-Editable)'}
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {/* Unified Idle Sleep */}
              <label className="block space-y-1">
                <span className="text-xs font-medium text-secondary">
                  {isZh ? '空闲自动休眠（保卡时长）' : 'Idle Auto-Sleep'}
                </span>
                <div className="relative">
                  <select
                    data-testid="edit-idle-sleep-select"
                    disabled={!hasAdminScope}
                    value={editSleepSeconds}
                    onChange={(e) => setEditSleepSeconds(Number(e.target.value))}
                    className="h-9 w-full appearance-none rounded-xl border border-hairline bg-canvas pl-3 pr-7 text-xs text-ink focus:border-brand focus:bg-surface focus:outline-none cursor-pointer"
                  >
                    {editSleepSeconds === 0 && (
                      <option value={0}>
                        {isZh
                          ? '仅手动 / 达 CU 护栏休眠（不自动自愈）'
                          : 'Manual / CU Cap Only (no self-heal)'}
                      </option>
                    )}
                    {hasCustomSleepValue && (
                      <option value={editSleepSeconds}>
                        {isZh
                          ? `自定义 (${Math.round(editSleepSeconds / 60)} 分钟)`
                          : `Custom (${Math.round(editSleepSeconds / 60)} min)`}
                      </option>
                    )}
                    {UNIFIED_IDLE_SLEEP_OPTIONS.map((opt) => (
                      <option key={opt.seconds} value={opt.seconds}>
                        {isZh ? opt.zh : opt.en}
                      </option>
                    ))}
                  </select>
                  <CaretDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                </div>
              </label>

              {/* Daily CU Cap */}
              <div className="space-y-1">
                <label className="block text-xs font-medium text-secondary">
                  {isZh ? '每日 CU 上限 (0.5–1000)' : 'Daily CU Cap (0.5–1000)'}
                </label>
                <input
                  type="number"
                  min={0.5}
                  max={1000}
                  step={0.5}
                  disabled={!hasAdminScope}
                  data-testid="edit-max-daily-cu"
                  value={editMaxDailyCu}
                  onChange={(e) => setEditMaxDailyCu(Number(e.target.value))}
                  className="h-9 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-xs text-ink focus:border-brand focus:bg-surface focus:outline-none tabular"
                />
                {dynamicCuChips.length > 0 && (
                  <div className="flex flex-wrap gap-1 pt-0.5">
                    {dynamicCuChips.map((chip) => (
                      <button
                        key={chip.value}
                        type="button"
                        disabled={!hasAdminScope}
                        onClick={() => setEditMaxDailyCu(chip.value)}
                        className={`rounded-md border px-1.5 py-0.5 font-mono text-[10.5px] cursor-pointer ${
                          Math.abs(editMaxDailyCu - chip.value) < 0.01
                            ? 'border-brand bg-brand-soft text-brand font-semibold'
                            : 'border-hairline bg-canvas text-secondary hover:border-brand-border'
                        }`}
                      >
                        {chip.label}
                      </button>
                    ))}
                  </div>
                )}
                <span className="block text-[11px] text-muted">{coverageText}</span>
              </div>
            </div>

            {isLowBudgetWarn && (
              <div className="flex items-start gap-1.5 rounded-lg border border-warn/40 bg-warn-soft/30 px-2.5 py-2 text-[11.5px] text-warn">
                <WarningCircle className="h-3.5 w-3.5 shrink-0 mt-0.5" />
                <span>
                  {isZh
                    ? `当前上限不足最高档显卡 (${ladderRange?.maxGpu}) 跑满 1 小时。`
                    : `Daily cap covers < 1h on top tier (${ladderRange?.maxGpu}).`}
                </span>
              </div>
            )}

            {/* Schedule Config */}
            <div
              className={`rounded-xl border p-3 space-y-2.5 ${
                schedEnabled ? 'border-brand-border bg-brand-soft/20' : 'border-hairline bg-canvas'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 text-xs font-semibold text-ink">
                  <Clock className="h-4 w-4 text-brand" />
                  <span>{isZh ? '定时自动抢卡开服' : 'Scheduled Auto-Wake'}</span>
                </div>
                <label className="inline-flex items-center gap-1.5 text-xs text-secondary cursor-pointer">
                  <input
                    type="checkbox"
                    disabled={!hasAdminScope}
                    checked={schedEnabled}
                    onChange={(e) => setSchedEnabled(e.target.checked)}
                    className="rounded border-hairline accent-brand"
                  />
                  <span>{isZh ? '启用定时' : 'Enable'}</span>
                </label>
              </div>

              {schedEnabled && (
                <div className="space-y-2.5">
                  <div className="grid grid-cols-2 gap-2">
                    <label className="block space-y-1">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="text-secondary">{isZh ? '时区' : 'TZ'}</span>
                        <span className="font-mono text-muted tabular">
                          {liveClock} {tzCode}
                        </span>
                      </div>
                      <select
                        disabled={!hasAdminScope}
                        value={schedTz}
                        onChange={(e) => {
                          const nextTz = e.target.value as StudioScheduleTimezone;
                          setSchedTz(nextTz);
                          if (!userPickedSchedDateRef.current) {
                            setSchedDate(defaultTomorrowDate(nextTz));
                          }
                        }}
                        className="h-8 w-full rounded-lg border border-hairline bg-surface px-2 text-xs text-ink"
                      >
                        {SCHEDULE_TZ_OPTIONS.map((item) => (
                          <option key={item.tz} value={item.tz}>
                            {isZh ? item.zh : item.en}
                          </option>
                        ))}
                      </select>
                    </label>
                    <label className="block space-y-1">
                      <span className="text-[11px] text-secondary">{isZh ? '重复' : 'Repeat'}</span>
                      <select
                        disabled={!hasAdminScope}
                        value={schedRepeat}
                        onChange={(e) => setSchedRepeat(e.target.value as StudioScheduleRepeat)}
                        className="h-8 w-full rounded-lg border border-hairline bg-surface px-2 text-xs text-ink"
                      >
                        <option value="daily">{isZh ? '每天' : 'Daily'}</option>
                        <option value="weekdays">{isZh ? '工作日' : 'Weekdays'}</option>
                        <option value="once">{isZh ? '单次' : 'One-time'}</option>
                      </select>
                    </label>
                  </div>

                  <div className="grid grid-cols-2 gap-2">
                    <label className="block space-y-1">
                      <span className="text-[11px] text-secondary">
                        {isZh ? `时间 (${tzCode})` : `Time (${tzCode})`}
                      </span>
                      <input
                        type="time"
                        disabled={!hasAdminScope}
                        value={schedTime}
                        onChange={(e) => setSchedTime(e.target.value)}
                        className="h-8 w-full rounded-lg border border-hairline bg-surface px-2 font-mono text-xs text-ink"
                      />
                    </label>
                    {schedRepeat === 'once' ? (
                      <label className="block space-y-1">
                        <span className="text-[11px] text-secondary">{isZh ? '日期' : 'Date'}</span>
                        <input
                          type="date"
                          disabled={!hasAdminScope}
                          value={schedDate}
                          onChange={(e) => {
                            userPickedSchedDateRef.current = true;
                            setSchedDate(e.target.value);
                          }}
                          className="h-8 w-full rounded-lg border border-hairline bg-surface px-2 font-mono text-xs text-ink"
                        />
                      </label>
                    ) : (
                      <label className="block space-y-1">
                        <span className="text-[11px] text-secondary">{isZh ? '缺卡策略' : 'If Busy'}</span>
                        <select
                          disabled={!hasAdminScope}
                          value={schedBehavior}
                          onChange={(e) => {
                            const next = e.target.value as StudioScheduleBehavior;
                            setSchedBehavior(next);
                            if (next === 'hunt' && isSleeping && !editHuntEnabled) {
                              setEditHuntEnabled(true);
                            }
                          }}
                          className="h-8 w-full rounded-lg border border-hairline bg-surface px-2 text-xs text-ink"
                        >
                          <option value="hunt">{isZh ? '0 CU 后台蹲卡' : '0 CU Hunt'}</option>
                          <option value="once">{isZh ? '单轮尝试' : 'Once'}</option>
                        </select>
                      </label>
                    )}
                  </div>
                  {schedRepeat === 'once' && (
                    <label className="block space-y-1">
                      <span className="text-[11px] text-secondary">{isZh ? '缺卡策略' : 'If Busy'}</span>
                      <select
                        disabled={!hasAdminScope}
                        value={schedBehavior}
                        onChange={(e) => {
                          const next = e.target.value as StudioScheduleBehavior;
                          setSchedBehavior(next);
                          if (next === 'hunt' && isSleeping && !editHuntEnabled) {
                            setEditHuntEnabled(true);
                          }
                        }}
                        className="h-8 w-full rounded-lg border border-hairline bg-surface px-2 text-xs text-ink"
                      >
                        <option value="hunt">{isZh ? '0 CU 后台蹲卡' : '0 CU Hunt'}</option>
                        <option value="once">{isZh ? '单轮尝试' : 'Once'}</option>
                      </select>
                    </label>
                  )}
                </div>
              )}
            </div>

            {/* SLEEPING-ONLY HARDWARE & MODEL PARAMETERS */}
            <div className="rounded-xl border border-hairline bg-canvas/70 p-3.5 space-y-3">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-ink">
                  {isZh ? '抢卡阶梯与模型引擎参数' : 'GPU Hunting Ladder & Model Config'}
                </span>
                {!isSleeping && (
                  <span className="text-warn font-medium">
                    {isZh ? '需先休眠才能修改' : 'Sleep first to edit'}
                  </span>
                )}
              </div>

              {/* Full HuntingLadderEditor (no conflicting GPU dropdown) */}
              <HuntingLadderEditor
                locale={locale}
                availableAccelerators={availableGpus}
                supportsHighMem={supportsHighMem}
                templates={ENDPOINT_HUNTING_TEMPLATES}
                tierCompatibilityMap={editCompatMap}
                tiers={editFallbackTiers}
                onChangeTiers={setEditFallbackTiers}
                huntEnabled={editHuntEnabled}
                onChangeHuntEnabled={setEditHuntEnabled}
                huntMaxSeconds={editHuntMaxSeconds}
                onChangeHuntMaxSeconds={setEditHuntMaxSeconds}
                interTierCooldownSeconds={editInterTierCooldown}
                onChangeInterTierCooldownSeconds={setEditInterTierCooldown}
                roundBackoffSeconds={editRoundBackoff}
                onChangeRoundBackoffSeconds={setEditRoundBackoff}
                disabled={!isSleeping || !hasAdminScope}
                activeAccelerator={endpoint.active_accelerator}
                readOnlyNotice={
                  isZh
                    ? '端点运行中或蹲卡中，请先休眠/取消蹲卡后再调整抢卡阶梯。'
                    : 'Sleep or cancel hunting before modifying the GPU ladder.'
                }
              />

              {/* Model ID */}
              <label className="block space-y-1">
                <span className="text-xs font-medium text-secondary">
                  {isZh ? 'Hugging Face 模型 ID' : 'Hugging Face Model ID'}
                </span>
                <input
                  type="text"
                  disabled={!isSleeping || !hasAdminScope}
                  value={editModelName}
                  onChange={(e) => setEditModelName(e.target.value)}
                  onBlur={() => setEditModelName((v) => sanitizeHfModelInput(v))}
                  className="h-9 w-full rounded-xl border border-hairline bg-surface px-3 font-mono text-xs text-ink disabled:opacity-55 focus:border-brand focus:outline-none"
                />
              </label>

              <div className="grid grid-cols-2 gap-2.5">
                <label className="block space-y-1">
                  <span className="text-xs font-medium text-secondary">
                    {isZh ? '推理引擎' : 'Engine'}
                  </span>
                  <select
                    disabled={!isSleeping || !hasAdminScope}
                    value={editEngine}
                    onChange={(e) => setEditEngine(e.target.value as EngineKind)}
                    className="h-9 w-full rounded-xl border border-hairline bg-surface px-2.5 font-mono text-xs text-ink disabled:opacity-55"
                  >
                    <option value="auto">auto</option>
                    {endpoint.engine === 'comfyui' && <option value="comfyui">comfyui</option>}
                    <option value="llamacpp">llamacpp</option>
                    <option value="vllm">vllm</option>
                    <option value="strata">strata</option>
                    <option value="magnitude">magnitude</option>
                  </select>
                </label>

                <label className="block space-y-1">
                  <span className="text-xs font-medium text-secondary">
                    {isZh ? '固定 Revision' : 'Revision'}
                  </span>
                  <input
                    type="text"
                    disabled={!isSleeping || !hasAdminScope}
                    value={editModelRevision}
                    onChange={(e) => setEditModelRevision(e.target.value)}
                    placeholder="main / commit sha"
                    className="h-9 w-full rounded-xl border border-hairline bg-surface px-2.5 font-mono text-xs text-ink disabled:opacity-55"
                  />
                </label>
              </div>

              {isEditLlama && (
                <label className="block space-y-1">
                  <span className="text-xs font-medium text-secondary">
                    {isZh ? 'GGUF 权重文件 (model_file)' : 'GGUF File (model_file)'}
                  </span>
                  <input
                    type="text"
                    disabled={!isSleeping || !hasAdminScope}
                    value={editModelFile}
                    onChange={(e) => setEditModelFile(e.target.value)}
                    placeholder="e.g. Qwen3.5-35B-A3B-Q4_K_M.gguf"
                    className="h-9 w-full rounded-xl border border-hairline bg-surface px-3 font-mono text-xs text-ink disabled:opacity-55"
                  />
                </label>
              )}

              <div className="grid grid-cols-2 gap-2.5">
                {isEditLlama ? (
                  <label className="block space-y-1">
                    <span className="text-xs font-medium text-secondary">KV Cache</span>
                    <select
                      disabled={!isSleeping || !hasAdminScope}
                      value={editKvCacheType}
                      onChange={(e) => setEditKvCacheType(e.target.value as KvCacheType)}
                      className="h-9 w-full rounded-xl border border-hairline bg-surface px-2.5 font-mono text-xs text-ink disabled:opacity-55"
                    >
                      <option value="f16">f16</option>
                      <option value="q8_0">q8_0</option>
                      <option value="q4_0">q4_0</option>
                    </select>
                  </label>
                ) : (
                  <label className="block space-y-1">
                    <span className="text-xs font-medium text-secondary">
                      {isZh ? '量化' : 'Quantization'}
                    </span>
                    <select
                      disabled={!isSleeping || !hasAdminScope}
                      value={editQuantization}
                      onChange={(e) => setEditQuantization(e.target.value)}
                      className="h-9 w-full rounded-xl border border-hairline bg-surface px-2.5 font-mono text-xs text-ink disabled:opacity-55"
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
                    disabled={!isSleeping || !hasAdminScope}
                    value={editMaxModelLen}
                    onChange={(e) => setEditMaxModelLen(e.target.value)}
                    placeholder="auto"
                    className="h-9 w-full rounded-xl border border-hairline bg-surface px-2.5 font-mono text-xs text-ink disabled:opacity-55"
                  />
                </label>
              </div>

              {isEditLlama && (
                <div className="grid grid-cols-3 gap-2.5">
                  <label className="block space-y-1">
                    <span className="text-xs font-medium text-secondary">n_gpu_layers</span>
                    <input
                      type="number"
                      min={-1}
                      max={256}
                      disabled={!isSleeping || !hasAdminScope}
                      value={editNGpuLayers}
                      onChange={(e) => setEditNGpuLayers(Number(e.target.value))}
                      className="h-9 w-full rounded-xl border border-hairline bg-surface px-2.5 font-mono text-xs text-ink disabled:opacity-55"
                    />
                  </label>
                  <label className="block space-y-1">
                    <span className="text-xs font-medium text-secondary">parallel_slots</span>
                    <input
                      type="number"
                      min={1}
                      max={16}
                      disabled={!isSleeping || !hasAdminScope}
                      value={editParallelSlots}
                      onChange={(e) => setEditParallelSlots(Number(e.target.value))}
                      className="h-9 w-full rounded-xl border border-hairline bg-surface px-2.5 font-mono text-xs text-ink disabled:opacity-55"
                    />
                  </label>
                  <label className="flex items-end pb-2 gap-2 cursor-pointer">
                    <input
                      type="checkbox"
                      disabled={!isSleeping || !hasAdminScope}
                      checked={editFlashAttn}
                      onChange={(e) => setEditFlashAttn(e.target.checked)}
                      className="h-4 w-4 rounded border-hairline accent-brand"
                    />
                    <span className="text-xs font-medium text-secondary">Flash Attn</span>
                  </label>
                </div>
              )}

              {isSleeping && hasAdminScope && (
                <label className="flex items-center gap-2 pt-1 text-xs text-secondary cursor-pointer">
                  <input
                    type="checkbox"
                    checked={editAllowRiskyDeploy}
                    onChange={(e) => setEditAllowRiskyDeploy(e.target.checked)}
                    className="h-4 w-4 rounded border-hairline accent-brand"
                  />
                  <span>
                    {isZh
                      ? '如变更后存在非确定性风险，允许试部署 (allow_risky_deploy)'
                      : 'Allow trial deployment if updated config has non-deterministic risks'}
                  </span>
                </label>
              )}
            </div>
          </div>
        </div>

        {/* Sticky Footer */}
        <div className="flex shrink-0 items-center justify-end gap-2 border-t border-hairline bg-canvas/70 px-5 py-3.5">
          <Button variant="ghost" size="sm" onClick={onClose} disabled={saving}>
            {isZh ? '关闭' : 'Close'}
          </Button>
          {hasAdminScope && (
            <Button
              variant="primary"
              size="sm"
              data-testid="ep-edit-save-btn"
              disabled={
                saving ||
                powerBusy ||
                recoveryBusy ||
                !Number.isFinite(editMaxDailyCu) ||
                editMaxDailyCu < 0.5 ||
                editMaxDailyCu > 1000
              }
              onClick={() => void handleSave()}
            >
              {saving
                ? isZh
                  ? '保存中…'
                  : 'Saving…'
                : isZh
                  ? '保存更改'
                  : 'Save Changes'}
            </Button>
          )}
        </div>
      </div>
    </div>,
    document.body
  );
};

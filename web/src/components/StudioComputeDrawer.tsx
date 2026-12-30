import {
  ArrowsClockwise,
  BellRinging,
  CaretDown,
  CaretRight,
  CheckCircle,
  CircleNotch,
  Clock,
  Copy,
  Globe,
  Info,
  Lightning,
  LinkBreak,
  MoonStars,
  PaperPlaneTilt,
  Play,
  SlidersHorizontal,
  TerminalWindow,
  X,
} from '@phosphor-icons/react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type {
  AcceleratorTierSpec,
  AccountRecord,
  ApiClient,
  ImagePresetInfo,
  MediaStudioRuntimeLogsResponse,
  MediaStudioRuntimeResponse,
  ProviderInfo,
  StudioScheduleBehavior,
  StudioScheduleConfig,
  StudioScheduleRepeat,
  StudioScheduleTimezone,
} from '../lib/api';
import { providerSupportsEndpoints } from '../lib/billing';
import {
  formatAccountStatus,
  formatEndpointPauseReason,
  formatEndpointState,
  type Locale,
} from '../lib/i18n';
import { useFocusTrap } from '../lib/useFocusTrap';
import { AdoptColabSessionModal } from './AdoptColabSessionModal';
import { HUNTING_STRATEGY_TEMPLATES, HuntingLadderEditor } from './HuntingLadderEditor';
import { Badge, Button } from './ui/primitives';

interface StudioComputeDrawerProps {
  open: boolean;
  onClose: () => void;
  client: ApiClient;
  locale: Locale;
  canManageEndpoints: boolean;
  accounts: AccountRecord[];
  providers: ProviderInfo[];
  models: ImagePresetInfo[];
  runtime: MediaStudioRuntimeResponse | null;
  onNotify: (tone: 'ok' | 'danger', message: string) => void;
  onSaved: () => Promise<void>;
}

const IDLE_SLEEP_OPTIONS: ReadonlyArray<{ seconds: number; zh: string; en: string }> = [
  { seconds: 900, zh: '15 分钟无任务', en: '15 min idle' },
  { seconds: 1800, zh: '30 分钟无任务', en: '30 min idle' },
  { seconds: 3600, zh: '1 小时无任务', en: '1 hour idle' },
  { seconds: 7200, zh: '2 小时无任务', en: '2 hours idle' },
  { seconds: 14400, zh: '4 小时无任务（保卡推荐）', en: '4 hours idle (Keep GPU)' },
  { seconds: 21600, zh: '6 小时无任务', en: '6 hours idle' },
  { seconds: 43200, zh: '12 小时无任务（长驻保卡）', en: '12 hours idle (Long hold)' },
  { seconds: 0, zh: '不自动休眠（仅手动 / 达 CU 护栏）', en: 'Manual / CU Cap Only' },
];

const SCHEDULE_TZ_OPTIONS: ReadonlyArray<{
  tz: StudioScheduleTimezone;
  code: string;
  zh: string;
  en: string;
}> = [
  { tz: 'Asia/Singapore', code: 'SGT', zh: '新加坡时间 (SGT · UTC+8)', en: 'Singapore (SGT · UTC+8)' },
  { tz: 'Asia/Tokyo', code: 'JST', zh: '东京时间 (JST · UTC+9)', en: 'Tokyo (JST · UTC+9)' },
];

function formatLiveClockInTz(tz: StudioScheduleTimezone): string {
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

function defaultTomorrowDate(): string {
  return new Date(Date.now() + 86_400_000).toISOString().slice(0, 10);
}

function formatGiB(bytes: number): string {
  return (bytes / 1024 ** 3).toFixed(2);
}

function formatEtaShort(seconds: number | null | undefined, isZh: boolean): string {
  if (seconds == null || seconds < 0 || seconds > 7200) return '';
  if (seconds < 60) return isZh ? `剩 ${seconds}s` : `~${seconds}s`;
  const m = Math.floor(seconds / 60);
  const s = seconds % 60;
  return isZh ? `剩 ${m}m${String(s).padStart(2, '0')}s` : `~${m}m${String(s).padStart(2, '0')}s`;
}

export function formatIdleTtlShort(seconds: number, isZh: boolean): string {
  if (seconds <= 0) return isZh ? '仅手动/护栏休眠' : 'Manual / CU Cap';
  if (seconds >= 3600 && seconds % 3600 === 0) {
    return isZh ? `空闲 ${seconds / 3600}h 休眠` : `${seconds / 3600}h idle sleep`;
  }
  return isZh ? `空闲 ${Math.round(seconds / 60)}m 休眠` : `${Math.round(seconds / 60)}m idle sleep`;
}

export function StudioComputeDrawer({
  open,
  onClose,
  client,
  locale,
  canManageEndpoints,
  accounts,
  providers,
  models,
  runtime,
  onNotify,
  onSaved,
}: StudioComputeDrawerProps) {
  const isZh = locale === 'zh';
  const dialogRef = useRef<HTMLDivElement | null>(null);

  const gpuAccounts = useMemo(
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

  const [accountId, setAccountId] = useState('');
  const [tiers, setTiers] = useState<AcceleratorTierSpec[]>([
    ...HUNTING_STRATEGY_TEMPLATES[0].tiers,
  ]);
  const [huntEnabled, setHuntEnabled] = useState(true);
  const [huntMaxSeconds, setHuntMaxSeconds] = useState(3600);
  const [interTierCooldownSeconds, setInterTierCooldownSeconds] = useState(15);
  const [roundBackoffSeconds, setRoundBackoffSeconds] = useState<number[]>([90, 180, 300, 600]);
  const [maxDailyCu, setMaxDailyCu] = useState(35);
  const [idleTtlSeconds, setIdleTtlSeconds] = useState(7200);
  const [adoptModalOpen, setAdoptModalOpen] = useState(false);
  const [confirmDetach, setConfirmDetach] = useState(false);

  useFocusTrap(dialogRef, open && !adoptModalOpen);

  // Live Deploy & Model Logs Panel state
  const [logsOpen, setLogsOpen] = useState(false);
  const [logTab, setLogTab] = useState<'all' | 'control' | 'remote'>('all');
  const [logsData, setLogsData] = useState<MediaStudioRuntimeLogsResponse | null>(null);
  const [logsRefreshingRemote, setLogsRefreshingRemote] = useState(false);
  const logBoxRef = useRef<HTMLPreElement | null>(null);

  // Global Telegram Notification state
  const [tgOpen, setTgOpen] = useState(false);
  const [tgEnabled, setTgEnabled] = useState(false);
  const [tgChatId, setTgChatId] = useState('');
  const [tgBotTokenInput, setTgBotTokenInput] = useState('');
  const [tgTokenConfigured, setTgTokenConfigured] = useState(false);
  const [tgTokenHint, setTgTokenHint] = useState<string | null>(null);
  const [tgClearToken, setTgClearToken] = useState(false);
  const [tgNotifyWarm, setTgNotifyWarm] = useState(true);
  const [tgNotifyPrewarm, setTgNotifyPrewarm] = useState(true);
  const [tgNotifyError, setTgNotifyError] = useState(true);
  const [tgNotifySleep, setTgNotifySleep] = useState(false);
  const [tgSaving, setTgSaving] = useState(false);
  const [tgTesting, setTgTesting] = useState(false);

  // Scheduled Service Creation state
  const [schedEnabled, setSchedEnabled] = useState(false);
  const [schedTz, setSchedTz] = useState<StudioScheduleTimezone>('Asia/Singapore');
  const [schedRepeat, setSchedRepeat] = useState<StudioScheduleRepeat>('daily');
  const [schedTime, setSchedTime] = useState('07:30');
  const [schedDate, setSchedDate] = useState(defaultTomorrowDate);
  const [schedBehavior, setSchedBehavior] = useState<StudioScheduleBehavior>('hunt');
  const [prewarmModelId, setPrewarmModelId] = useState<string>('');
  const [prewarmLoadVram, setPrewarmLoadVram] = useState<boolean>(false);
  const [liveClock, setLiveClock] = useState(() => formatLiveClockInTz('Asia/Singapore'));

  const [saving, setSaving] = useState(false);
  const [powerBusy, setPowerBusy] = useState(false);
  const [recoveryBusy, setRecoveryBusy] = useState(false);

  // Hydrate form whenever drawer opens
  useEffect(() => {
    if (!open) return;
    const defaultAcc =
      gpuAccounts.find((a) => a.provider === 'colab') ?? gpuAccounts[0] ?? null;

    if (runtime?.configured) {
      setAccountId(runtime.account_id || defaultAcc?.id || '');
      setTiers(
        runtime.accelerator_fallback.length > 0
          ? runtime.accelerator_fallback.map((t) => ({ ...t }))
          : [{ accelerator: runtime.accelerator || 'G4', high_mem: true }]
      );
      setHuntEnabled(Boolean(runtime.hunting_config?.enabled));
      setHuntMaxSeconds(runtime.hunting_config?.max_duration_seconds ?? 3600);
      setInterTierCooldownSeconds(
        Math.max(10, runtime.hunting_config?.inter_tier_cooldown_seconds ?? 15)
      );
      setRoundBackoffSeconds(
        runtime.hunting_config?.round_backoff_seconds &&
          runtime.hunting_config.round_backoff_seconds.length > 0
          ? runtime.hunting_config.round_backoff_seconds.map((v) => Math.max(60, v))
          : [90, 180, 300, 600]
      );
      setConfirmDetach(false);
      setMaxDailyCu(runtime.max_daily_cu ?? 35);
      setIdleTtlSeconds(runtime.idle_ttl_seconds ?? 7200);
      const sc = runtime.schedule_config;
      setSchedEnabled(Boolean(sc?.enabled));
      setSchedTz(sc?.timezone ?? 'Asia/Singapore');
      setSchedRepeat(sc?.repeat ?? 'daily');
      setSchedTime(sc?.time_hhmm ?? '07:30');
      setSchedDate(sc?.once_date || defaultTomorrowDate());
      setSchedBehavior(sc?.behavior ?? 'hunt');
      setPrewarmModelId(runtime.prewarm_model_id || '');
      setPrewarmLoadVram(Boolean(runtime.prewarm_load_vram && runtime.prewarm_model_id));
    } else {
      const acc = defaultAcc;
      const pInfo = providers.find((p) => p.name === acc?.provider);
      const advertised = (pInfo?.accelerators ?? [])
        .map((a) => a.toUpperCase())
        .filter((a) => a !== 'CPU');
      const supportsHm = Boolean(pInfo?.supports_high_mem || acc?.provider === 'colab');
      const matched = HUNTING_STRATEGY_TEMPLATES[0].tiers
        .filter((t) => advertised.includes(t.accelerator))
        .map((t) => ({ accelerator: t.accelerator, high_mem: supportsHm && t.high_mem }));
      setAccountId(acc?.id || '');
      setTiers(
        matched.length > 0
          ? matched
          : advertised.slice(0, 3).map((g) => ({ accelerator: g, high_mem: supportsHm && g !== 'T4' }))
      );
      setHuntEnabled(true);
      setHuntMaxSeconds(3600);
      setInterTierCooldownSeconds(15);
      setRoundBackoffSeconds([90, 180, 300, 600]);
      setMaxDailyCu(35);
      setIdleTtlSeconds(7200);
      setSchedEnabled(false);
      setSchedTz('Asia/Singapore');
      setSchedRepeat('daily');
      setSchedTime('07:30');
      setSchedDate(defaultTomorrowDate());
      setSchedBehavior('hunt');
      setPrewarmModelId('');
      setPrewarmLoadVram(false);
    }
  }, [open, runtime, gpuAccounts, providers]);

  // Auto-open live logs when active booting/hunting/prewarming/error
  useEffect(() => {
    if (!open) return;
    const pwSt = runtime?.prewarm_status?.status;
    if (
      runtime?.state === 'hunting' ||
      runtime?.state === 'warming' ||
      runtime?.state === 'error' ||
      pwSt === 'downloading' ||
      pwSt === 'loading'
    ) {
      setLogsOpen(true);
    }
  }, [open, runtime?.state, runtime?.prewarm_status?.status]);

  // Fetch global Telegram notification settings when drawer opens
  useEffect(() => {
    if (!open || !canManageEndpoints) return;
    let cancelled = false;
    void client
      .getTelegramNotificationConfig()
      .then((cfg) => {
        if (cancelled) return;
        setTgEnabled(cfg.enabled);
        setTgChatId(cfg.chat_id);
        setTgTokenConfigured(cfg.bot_token_configured);
        setTgTokenHint(cfg.bot_token_hint);
        setTgBotTokenInput('');
        setTgClearToken(false);
        setTgNotifyWarm(cfg.notify_on_warm);
        setTgNotifyPrewarm(cfg.notify_on_prewarm_ready);
        setTgNotifyError(cfg.notify_on_error);
        setTgNotifySleep(cfg.notify_on_sleep);
      })
      .catch(() => {
        // Ignore if user lacks webhooks:manage scope
      });
    return () => {
      cancelled = true;
    };
  }, [open, canManageEndpoints, client]);

  const fetchRuntimeLogs = useCallback(
    async (refreshRemote = false) => {
      if (!runtime?.configured) return;
      if (refreshRemote) setLogsRefreshingRemote(true);
      try {
        const res = await client.getMediaStudioRuntimeLogs({
          tail: 160,
          refreshRemote,
        });
        setLogsData(res);
      } catch {
        // Non-fatal: keep previous snapshot
      } finally {
        if (refreshRemote) setLogsRefreshingRemote(false);
      }
    },
    [client, runtime?.configured]
  );

  useEffect(() => {
    if (!open || !logsOpen || !runtime?.configured) return;
    void fetchRuntimeLogs(false);
    const id = window.setInterval(() => {
      void fetchRuntimeLogs(false);
    }, 3000);
    return () => window.clearInterval(id);
  }, [open, logsOpen, runtime?.configured, fetchRuntimeLogs]);

  // Live timezone clock
  useEffect(() => {
    if (!open) return;
    setLiveClock(formatLiveClockInTz(schedTz));
    const timer = window.setInterval(() => {
      setLiveClock(formatLiveClockInTz(schedTz));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [open, schedTz]);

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
    () => (runtime?.account_id ? accounts.find((a) => a.id === runtime.account_id) ?? null : null),
    [accounts, runtime?.account_id]
  );
  const selectableAccounts = useMemo(() => {
    if (!backingAccount || gpuAccounts.some((a) => a.id === backingAccount.id)) {
      return gpuAccounts;
    }
    return [backingAccount, ...gpuAccounts];
  }, [backingAccount, gpuAccounts]);
  const isBackingAccountFrozen = backingAccount?.status === 'frozen';

  const selectedAccount = useMemo(
    () => accounts.find((a) => a.id === accountId) ?? null,
    [accounts, accountId]
  );
  const selectedProvider = useMemo(
    () => providers.find((p) => p.name === selectedAccount?.provider) ?? null,
    [providers, selectedAccount]
  );
  const availableGpus = useMemo(
    () =>
      (selectedProvider?.accelerators ?? [])
        .map((a) => a.toUpperCase())
        .filter((a) => a !== 'CPU'),
    [selectedProvider]
  );
  const supportsHighMem = Boolean(
    selectedProvider?.supports_high_mem || selectedAccount?.provider === 'colab'
  );

  const isHardwareLocked = Boolean(runtime?.configured && runtime.state !== 'sleeping');

  const handleAccountChange = (nextId: string) => {
    setAccountId(nextId);
    const nextAcc = accounts.find((a) => a.id === nextId);
    const nextProv = providers.find((p) => p.name === nextAcc?.provider);
    const nextGpus = (nextProv?.accelerators ?? [])
      .map((a) => a.toUpperCase())
      .filter((a) => a !== 'CPU');
    const nextHm = Boolean(nextProv?.supports_high_mem || nextAcc?.provider === 'colab');
    setTiers((prev) => {
      const kept = prev
        .filter((t) => nextGpus.includes(t.accelerator.toUpperCase()))
        .map((t) => ({
          accelerator: t.accelerator.toUpperCase(),
          high_mem: nextHm ? t.high_mem : false,
        }));
      if (kept.length > 0) return kept;
      const tplMatch = HUNTING_STRATEGY_TEMPLATES[0].tiers
        .filter((t) => nextGpus.includes(t.accelerator))
        .map((t) => ({ accelerator: t.accelerator, high_mem: nextHm && t.high_mem }));
      if (tplMatch.length > 0) return tplMatch;
      return nextGpus.slice(0, 3).map((g) => ({ accelerator: g, high_mem: nextHm && g !== 'T4' }));
    });
  };

  const handleSave = async () => {
    if (!accountId) {
      onNotify(
        'danger',
        isZh ? '请先接入并选择一个支持 GPU 的算力账号' : 'Select an active GPU account first.'
      );
      return;
    }
    if (tiers.length === 0) {
      onNotify(
        'danger',
        isZh ? '请至少添加一个 GPU 抢卡档位' : 'Add at least one GPU tier to the ladder.'
      );
      return;
    }
    if (schedEnabled && schedRepeat === 'once' && !schedDate) {
      onNotify('danger', isZh ? '单次预约请选择启动日期' : 'Pick a date for one-time schedule.');
      return;
    }

    const normalizedTiers = tiers.map((t) => ({
      accelerator: t.accelerator.toUpperCase(),
      high_mem: supportsHighMem ? t.high_mem : false,
    }));
    const existingHunt = runtime?.hunting_config;
    const schedulePayload: StudioScheduleConfig = {
      enabled: schedEnabled,
      timezone: schedTz,
      repeat: schedRepeat,
      time_hhmm: schedTime || '07:30',
      once_date: schedRepeat === 'once' ? schedDate : null,
      behavior: schedBehavior,
    };

    setSaving(true);
    try {
      await client.upsertMediaStudioRuntime({
        account_id: accountId,
        name: runtime?.name || (isZh ? '创意工坊算力引擎' : 'Media Studio Compute Engine'),
        accelerator_fallback: isHardwareLocked
          ? runtime?.accelerator_fallback.length
            ? runtime.accelerator_fallback
            : normalizedTiers
          : normalizedTiers,
        hunting_config: isHardwareLocked && existingHunt
          ? existingHunt
          : {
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
        max_daily_cu: Math.max(1, Math.min(500, Number(maxDailyCu) || 35)),
        idle_ttl_seconds: idleTtlSeconds,
        max_session_seconds: Math.max(43200, idleTtlSeconds),
        schedule_config: schedulePayload,
        prewarm_model_id: prewarmModelId || null,
        prewarm_load_vram: Boolean(prewarmModelId && prewarmLoadVram),
      });
      await onSaved();
      onNotify(
        'ok',
        schedEnabled
          ? isZh
            ? `算力引擎已保存（已启用 ${schedTime} ${schedTz === 'Asia/Tokyo' ? 'JST' : 'SGT'} 定时创建服务）`
            : `Compute engine saved (scheduled at ${schedTime} ${schedTz === 'Asia/Tokyo' ? 'JST' : 'SGT'}).`
          : isZh
            ? '算力引擎配置已保存'
            : 'Compute engine settings saved.'
      );
      onClose();
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  const handleWake = async () => {
    setPowerBusy(true);
    try {
      const updated = await client.wakeMediaStudioRuntime();
      await onSaved();
      onNotify(
        'ok',
        updated.state === 'hunting'
          ? isZh
            ? '当前卡紧缺，已进入后台蹲卡模式（期间 0 CU）'
            : 'GPUs busy — hunting in background (0 CU).'
          : isZh
            ? `已抢到 ${updated.active_accelerator || updated.accelerator}${updated.active_high_mem ? ' (High-RAM)' : ''}，暗房就绪！`
            : `Acquired ${updated.active_accelerator || updated.accelerator} — studio ready!`
      );
    } catch (err) {
      await onSaved();
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setPowerBusy(false);
    }
  };

  const handleSleep = async (detachOnly = false) => {
    setPowerBusy(true);
    setConfirmDetach(false);
    try {
      await client.sleepMediaStudioRuntime({ detachOnly });
      await onSaved();
      onNotify(
        'ok',
        detachOnly
          ? isZh
            ? '已停止 ComfyUI 进程并解绑画室（浏览器 Colab 卡已保留，请记得手动断开）'
            : 'Detached Studio without terminating the browser Colab VM.'
          : runtime?.state === 'hunting'
            ? isZh
              ? '已取消后台蹲卡（0 CU）'
              : 'Cancelled GPU hunting (0 CU).'
            : isZh
              ? '已释放 GPU 并休眠回 0 CU，画廊作品永久保留'
              : 'Released GPU to 0 CU. Gallery remains intact.'
      );
    } catch (err) {
      await onSaved();
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setPowerBusy(false);
    }
  };

  const handleAdoptBrowserSession = async (remoteEndpointId: string) => {
    await client.adoptMediaStudioRuntime(remoteEndpointId, { wait: false });
    setLogsOpen(true);
    await onSaved();
    onNotify(
      'ok',
      isZh
        ? `画室已接管浏览器会话 (${remoteEndpointId})，正在部署 ComfyUI，请查看下方实时日志`
        : `Studio adopted browser session (${remoteEndpointId}); deploying ComfyUI.`
    );
  };

  const handleAcknowledgeStopped = async () => {
    if (!runtime?.runtime_id) return;
    setRecoveryBusy(true);
    try {
      await client.acknowledgeEndpointStopped(
        runtime.runtime_id,
        'Confirmed absent in provider console from Media Studio drawer'
      );
      await onSaved();
      onNotify(
        'ok',
        isZh
          ? '已确认远端无残留实例，算力引擎已恢复为休眠 (0 CU)'
          : 'Confirmed stopped — compute engine restored to sleeping (0 CU).'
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
      await onSaved();
      onNotify(
        'ok',
        isZh
          ? `账号 ${backingAccount.id} 已解冻恢复，可立即调整抢卡顺序并重新抢卡`
          : `Account ${backingAccount.id} unfrozen and ready.`
      );
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setRecoveryBusy(false);
    }
  };

  const handleSaveTelegram = async () => {
    setTgSaving(true);
    try {
      const payload = {
        enabled: tgEnabled,
        chat_id: tgChatId.trim(),
        bot_token: tgClearToken
          ? ''
          : tgBotTokenInput.trim()
            ? tgBotTokenInput.trim()
            : undefined,
        notify_on_warm: tgNotifyWarm,
        notify_on_prewarm_ready: tgNotifyPrewarm,
        notify_on_error: tgNotifyError,
        notify_on_sleep: tgNotifySleep,
      };
      const saved = await client.updateTelegramNotificationConfig(payload);
      setTgEnabled(saved.enabled);
      setTgChatId(saved.chat_id);
      setTgTokenConfigured(saved.bot_token_configured);
      setTgTokenHint(saved.bot_token_hint);
      setTgBotTokenInput('');
      setTgClearToken(false);
      onNotify(
        'ok',
        isZh ? 'Telegram 通知配置已加密保存' : 'Telegram notification settings saved.'
      );
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setTgSaving(false);
    }
  };

  const handleTestTelegram = async () => {
    setTgTesting(true);
    try {
      const res = await client.testTelegramNotification();
      onNotify(res.ok ? 'ok' : 'danger', res.detail);
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setTgTesting(false);
    }
  };

  if (!open) return null;

  const tzCode = schedTz === 'Asia/Tokyo' ? 'JST' : 'SGT';
  const curState = runtime?.state ?? 'sleeping';
  const activePrewarm = logsData?.prewarm_status ?? runtime?.prewarm_status ?? null;
  const activeStageDetail = logsData?.deploy_stage_detail || runtime?.deploy_stage_detail || '';
  const renderedLogLines = (() => {
    const cp = logsData?.control_plane_logs ?? [];
    const rw = logsData?.remote_worker_logs ?? [];
    if (logTab === 'control') return cp;
    if (logTab === 'remote') return rw;
    const merged: string[] = [];
    if (cp.length > 0) {
      merged.push('=== 抢卡 / 冷启动（控制面） ===', ...cp);
    }
    if (rw.length > 0) {
      if (merged.length > 0) merged.push('');
      merged.push('=== ComfyUI / 模型加载（远端 GPU） ===', ...rw);
    }
    return merged;
  })();

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-black/55 backdrop-blur-xs"
      onClick={() => !saving && !powerBusy && !recoveryBusy && onClose()}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-label={isZh ? '算力引擎与定时创建服务' : 'Studio Compute Engine'}
        className="w-full max-w-[490px] h-full bg-surface border-l border-hairline shadow-2xl flex flex-col animate-drawer-in"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-start justify-between gap-3 px-5 py-4 border-b border-hairline shrink-0">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <SlidersHorizontal className="h-4 w-4 text-brand shrink-0" />
              <h2 className="text-sm font-semibold text-ink">
                {isZh ? '算力引擎 · 抢卡与定时开服' : 'Compute Engine & Schedule'}
              </h2>
            </div>
            <p className="mt-0.5 text-xs text-muted">
              {isZh
                ? '与创作画廊完全解耦：所有图片/视频模型共享同一套按需 GPU 算力，关机停费 0 CU。'
                : 'Decoupled from gallery & models: one warm ComfyUI GPU serves every model on demand.'}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label={isZh ? '关闭算力引擎抽屉' : 'Close compute engine drawer'}
            className="rounded-lg p-1.5 text-muted hover:bg-subtle hover:text-ink cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Scrollable Body */}
        <div className="flex-1 overflow-y-auto px-5 py-4 space-y-4">
          {/* Live Status Card */}
          <div className="rounded-xl border border-hairline bg-canvas p-3.5 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Badge
                  tone={
                    curState === 'warm'
                      ? 'ok'
                      : curState === 'hunting' || curState === 'warming'
                        ? 'warn'
                        : curState === 'error'
                          ? 'danger'
                          : 'neutral'
                  }
                  mono={false}
                >
                  {runtime?.configured
                    ? formatEndpointState(curState, locale)
                    : isZh
                      ? '尚未初始化'
                      : 'Not Configured'}
                </Badge>
                {runtime?.configured && (
                  <span className="font-mono text-xs font-semibold text-ink">
                    {runtime.active_accelerator || runtime.accelerator}
                    {runtime.active_high_mem ? ' (High-RAM)' : ''}
                  </span>
                )}
                {runtime?.adopted_external && (
                  <Badge tone="brand" mono={false}>
                    {isZh ? '外部接管' : 'Adopted'}
                  </Badge>
                )}
              </div>
              {runtime?.configured && (
                <span className="font-mono text-xs text-muted tabular">
                  {runtime.daily_estimated_cu.toFixed(2)} / {runtime.max_daily_cu.toFixed(0)} CU
                </span>
              )}
            </div>

            <p className="text-xs text-secondary leading-relaxed">
              {runtime?.state === 'hunting' && (activeStageDetail || runtime.hunting_status_detail)
                ? activeStageDetail || runtime.hunting_status_detail
                : runtime?.state === 'warming'
                  ? activeStageDetail ||
                    (isZh
                      ? '正在按阶梯依次探测可用 GPU 并拉起无头 ComfyUI（多档探测+冷启动通常需 1～3 分钟，后台会自动推进，无需重复点击）。'
                      : 'Probing GPU tiers and bootstrapping headless ComfyUI (typically 1–3 min; progresses automatically in background).')
                  : runtime?.pause_reason
                  ? formatEndpointPauseReason(runtime.pause_reason, locale)
                  : runtime?.last_error && runtime.state === 'error'
                    ? runtime.last_error
                    : runtime?.configured
                      ? `${formatIdleTtlShort(runtime.idle_ttl_seconds, isZh)}${
                          runtime.prewarm_model_id
                            ? ` · ${isZh ? '开机预热：' : 'Prewarm: '}${runtime.prewarm_model_id}${
                                runtime.prewarm_load_vram ? ' (+VRAM)' : ''
                              }`
                            : ''
                        }${
                          runtime.next_schedule_label
                            ? ` · ${isZh ? '下次定时：' : 'Next: '}${runtime.next_schedule_label}`
                            : ''
                        }`
                      : isZh
                        ? '选择算力账号并保存下方配置后，即可一键抢卡或设置定时自动开服。'
                        : 'Choose a GPU account and save below to enable on-demand or scheduled wake.'}
            </p>

            {/* Live Prewarm Progress Bar */}
            {curState === 'warm' && activePrewarm && activePrewarm.status !== 'idle' && (
              <div
                className={`rounded-lg border px-3 py-2 space-y-1.5 text-[11.5px] ${
                  activePrewarm.status === 'ready'
                    ? 'border-ok/35 bg-ok/10 text-ok'
                    : activePrewarm.status === 'error'
                      ? 'border-warn/40 bg-warn/10 text-warn'
                      : 'border-brand-border bg-brand-soft/45 text-brand'
                }`}
              >
                <div className="flex items-center justify-between gap-2 font-medium">
                  <span className="inline-flex items-center gap-1.5 min-w-0 truncate">
                    {activePrewarm.status === 'ready' ? (
                      <CheckCircle className="h-3.5 w-3.5 shrink-0" weight="fill" />
                    ) : activePrewarm.status === 'downloading' || activePrewarm.status === 'loading' ? (
                      <CircleNotch className="h-3.5 w-3.5 animate-spin shrink-0" />
                    ) : null}
                    <span className="truncate">
                      {activePrewarm.status === 'downloading'
                        ? isZh
                          ? `正在下载模型权重 (${activePrewarm.file_index || 1}/${activePrewarm.file_total || '?'})`
                          : `Downloading weights (${activePrewarm.file_index || 1}/${activePrewarm.file_total || '?'})`
                        : activePrewarm.status === 'loading'
                          ? isZh
                            ? '正在将权重载入 ComfyUI 显存/内存缓存...'
                            : 'Preloading weights into ComfyUI memory...'
                          : activePrewarm.status === 'ready'
                            ? isZh
                              ? `${activePrewarm.model_id || '模型'} 预热完成，可直接秒出图`
                              : `${activePrewarm.model_id || 'Model'} prewarm ready`
                            : activePrewarm.detail || activePrewarm.status}
                    </span>
                  </span>
                  {activePrewarm.percent != null &&
                    (activePrewarm.status === 'downloading' || activePrewarm.status === 'ready') && (
                      <span className="font-mono font-semibold tabular shrink-0">
                        {activePrewarm.percent}%
                      </span>
                    )}
                </div>

                {(activePrewarm.status === 'downloading' || activePrewarm.status === 'loading') && (
                  <>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-surface/80">
                      <div
                        className={`h-full rounded-full bg-brand transition-all duration-500 ${
                          activePrewarm.percent == null ? 'w-2/3 animate-pulse' : ''
                        }`}
                        style={
                          activePrewarm.percent != null
                            ? { width: `${Math.max(3, Math.min(100, activePrewarm.percent))}%` }
                            : undefined
                        }
                      />
                    </div>
                    <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-0.5 font-mono text-[10.5px] text-secondary tabular">
                      <span className="truncate max-w-[230px]" title={activePrewarm.current_file || ''}>
                        {activePrewarm.current_file || activePrewarm.detail}
                      </span>
                      <span>
                        {activePrewarm.total_bytes > 0
                          ? `${formatGiB(activePrewarm.downloaded_bytes)} / ${formatGiB(activePrewarm.total_bytes)} GiB`
                          : ''}
                        {activePrewarm.speed_mb_s != null ? ` · ${activePrewarm.speed_mb_s.toFixed(0)} MB/s` : ''}
                        {formatEtaShort(activePrewarm.eta_seconds, isZh)
                          ? ` · ${formatEtaShort(activePrewarm.eta_seconds, isZh)}`
                          : ''}
                      </span>
                    </div>
                  </>
                )}
              </div>
            )}

            {(curState === 'error' || curState === 'stopping' || isBackingAccountFrozen) &&
              runtime?.configured && (() => {
                const isDetachPreservedError =
                  curState === 'error' &&
                  Boolean(
                    runtime.last_error?.startsWith('DETACH_FAILED') ||
                      runtime.last_error?.startsWith('DETACH_ALIAS_FAILED') ||
                      runtime.last_error?.startsWith('adopt_rollback_incomplete')
                  );
                return (
                <div className="rounded-lg border border-danger/35 bg-danger-soft/75 p-2.5 space-y-2 text-xs text-danger">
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
                        : 'GPU.Boats will not auto-terminate your browser Colab VM. Retry Detach Only, Force Stop & Release (0 CU), or Confirm Stopped if disconnected in Colab.'
                      : isZh
                        ? '请确认 Colab 控制台无运行中的遗留实例后，点击下方按钮恢复引擎休眠或解冻账号；若账号无 G4 权限，恢复后可在下方移除 G4 档位再抢卡。'
                        : 'After confirming no running session remains in the provider console, restore the engine to sleeping and/or unfreeze the account below.'}
                  </p>
                  {canManageEndpoints && (
                    <div className="flex flex-wrap items-center gap-2 pt-0.5">
                      {isDetachPreservedError && backingAccount?.provider === 'colab' && (
                        <>
                          <Button
                            variant="secondary"
                            size="sm"
                            disabled={recoveryBusy || powerBusy}
                            onClick={() => void handleSleep(true)}
                          >
                            {powerBusy ? (
                              <CircleNotch className="h-3.5 w-3.5 animate-spin" />
                            ) : (
                              <LinkBreak className="h-3.5 w-3.5" />
                            )}
                            {isZh ? '重试仅解绑保留卡' : 'Retry Detach Only'}
                          </Button>
                          <Button
                            variant="secondary"
                            size="sm"
                            disabled={recoveryBusy || powerBusy}
                            onClick={() => void handleSleep(false)}
                          >
                            {powerBusy ? (
                              <CircleNotch className="h-3.5 w-3.5 animate-spin" />
                            ) : (
                              <MoonStars className="h-3.5 w-3.5" />
                            )}
                            {isZh ? '强制停机释放 (0 CU)' : 'Force Stop & Release (0 CU)'}
                          </Button>
                        </>
                      )}
                      {(curState === 'error' || curState === 'stopping') && (
                        <Button
                          variant="secondary"
                          size="sm"
                          disabled={recoveryBusy || powerBusy}
                          onClick={() => void handleAcknowledgeStopped()}
                        >
                          {recoveryBusy ? (
                            <CircleNotch className="h-3.5 w-3.5 animate-spin" />
                          ) : null}
                          {isZh ? '确认已停机并恢复' : 'Confirm Stopped & Recover'}
                        </Button>
                      )}
                      {isBackingAccountFrozen && backingAccount && (
                        <Button
                          variant="secondary"
                          size="sm"
                          disabled={recoveryBusy || powerBusy}
                          onClick={() => void handleUnfreezeBackingAccount()}
                        >
                          {recoveryBusy ? (
                            <CircleNotch className="h-3.5 w-3.5 animate-spin" />
                          ) : null}
                          {isZh
                            ? `解冻账号 (${backingAccount.id})`
                            : `Unfreeze Account (${backingAccount.id})`}
                        </Button>
                      )}
                    </div>
                  )}
                </div>
                );
              })()}

            {runtime?.configured && (
              <div className="flex flex-wrap items-center gap-2 pt-1">
                {curState !== 'warm' && curState !== 'hunting' && (
                  <Button
                    variant="primary"
                    size="sm"
                    disabled={
                      powerBusy ||
                      recoveryBusy ||
                      curState === 'warming' ||
                      curState === 'error' ||
                      curState === 'stopping' ||
                      isBackingAccountFrozen
                    }
                    onClick={() => void handleWake()}
                  >
                    {powerBusy || curState === 'warming' ? (
                      <CircleNotch className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Play className="h-3.5 w-3.5" weight="fill" />
                    )}
                    {runtime.hunting_config?.enabled
                      ? isZh
                        ? '按阶梯立即抢卡'
                        : 'Grab GPU'
                      : isZh
                        ? '立即唤醒 GPU'
                        : 'Wake GPU'}
                  </Button>
                )}
                {(curState === 'sleeping' ||
                  curState === 'hunting' ||
                  (curState === 'error' &&
                    Boolean(runtime?.last_error?.includes('browser VM preserved')))) &&
                  canManageEndpoints &&
                  backingAccount?.provider === 'colab' && (
                    <Button
                      variant="secondary"
                      size="sm"
                      data-testid="studio-adopt-btn"
                      disabled={powerBusy || recoveryBusy || isBackingAccountFrozen}
                      onClick={() => setAdoptModalOpen(true)}
                    >
                      <Globe className="h-3.5 w-3.5 text-brand" />
                      {isZh ? '接管浏览器会话' : 'Adopt Browser Session'}
                    </Button>
                  )}
                {(curState === 'warm' || curState === 'hunting') && canManageEndpoints && (
                  <Button
                    variant="secondary"
                    size="sm"
                    disabled={powerBusy}
                    onClick={() => void handleSleep(false)}
                  >
                    <MoonStars className="h-3.5 w-3.5" />
                    {curState === 'hunting'
                      ? isZh
                        ? '取消蹲卡 (0 CU)'
                        : 'Cancel Hunt'
                      : isZh
                        ? '立即休眠释放 (0 CU)'
                        : 'Sleep & Release (0 CU)'}
                  </Button>
                )}
                {curState === 'warm' &&
                  canManageEndpoints &&
                  backingAccount?.provider === 'colab' &&
                  !confirmDetach && (
                    <Button
                      variant="ghost"
                      size="sm"
                      disabled={powerBusy}
                      onClick={() => setConfirmDetach(true)}
                    >
                      <LinkBreak className="h-3.5 w-3.5" />
                      {isZh ? '仅解绑保留卡' : 'Detach Only'}
                    </Button>
                  )}
              </div>
            )}

            {confirmDetach && curState === 'warm' && (
              <div className="rounded-lg border border-warn/45 bg-warn/10 p-2.5 space-y-2 text-[11.5px] text-warn">
                <p>
                  {isZh
                    ? '仅停止远端 ComfyUI 进程并解绑，不会关闭 Colab 运行时；Google 会继续扣 CU，直到你在浏览器手动断开。确定仅解绑吗？'
                    : 'Stops only ComfyUI and keeps the Colab VM alive (Colab will keep billing CU until disconnected manually). Continue?'}
                </p>
                <div className="flex items-center gap-2">
                  <Button
                    variant="secondary"
                    size="sm"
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

          {runtime?.configured && runtime.account_id && (
            <AdoptColabSessionModal
              open={adoptModalOpen}
              onClose={() => setAdoptModalOpen(false)}
              client={client}
              locale={locale}
              accountId={runtime.account_id}
              endpointId={runtime.runtime_id ?? undefined}
              targetLabel={runtime.name || (isZh ? '开源极简画室' : 'Media Studio')}
              onAdopt={handleAdoptBrowserSession}
            />
          )}

          {/* Collapsible Live Deployment & Model Loading Logs */}
          {runtime?.configured && (
            <div className="rounded-xl border border-hairline bg-canvas overflow-hidden">
              <button
                type="button"
                onClick={() => setLogsOpen((v) => !v)}
                className="flex w-full items-center justify-between gap-2 px-3.5 py-2.5 text-left hover:bg-subtle/60 transition-colors cursor-pointer"
              >
                <div className="flex items-center gap-2 text-xs font-semibold text-ink min-w-0">
                  <TerminalWindow className="h-4 w-4 text-brand shrink-0" />
                  <span>{isZh ? '实时部署与模型加载日志' : 'Live Deploy & Model Logs'}</span>
                  {logsData?.free_disk_gb != null && curState === 'warm' && (
                    <span className="font-mono text-[10.5px] font-normal text-muted">
                      {isZh
                        ? `剩 ${logsData.free_disk_gb.toFixed(1)} GiB 磁盘`
                        : `${logsData.free_disk_gb.toFixed(1)} GiB free`}
                    </span>
                  )}
                </div>
                {logsOpen ? (
                  <CaretDown className="h-3.5 w-3.5 text-muted shrink-0" />
                ) : (
                  <CaretRight className="h-3.5 w-3.5 text-muted shrink-0" />
                )}
              </button>

              {logsOpen && (
                <div className="border-t border-hairline px-3 py-2.5 space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="inline-flex rounded-lg border border-hairline bg-surface p-0.5 text-[11px]">
                      {(
                        [
                          { id: 'all', zh: '全部', en: 'All' },
                          { id: 'control', zh: '抢卡/冷启', en: 'Hunt/Boot' },
                          { id: 'remote', zh: '远端模型', en: 'Remote GPU' },
                        ] as const
                      ).map((t) => (
                        <button
                          key={t.id}
                          type="button"
                          onClick={() => setLogTab(t.id)}
                          className={`rounded-md px-2 py-0.5 font-medium transition-colors cursor-pointer ${
                            logTab === t.id
                              ? 'bg-brand text-white'
                              : 'text-secondary hover:text-ink'
                          }`}
                        >
                          {isZh ? t.zh : t.en}
                        </button>
                      ))}
                    </div>

                    <div className="flex items-center gap-1.5">
                      {curState === 'warm' && (
                        <button
                          type="button"
                          disabled={logsRefreshingRemote}
                          onClick={() => void fetchRuntimeLogs(true)}
                          title={
                            isZh
                              ? '向远端 GPU 拉取最新 ComfyUI 权重下载进度（8 秒节流）'
                              : 'Poll remote GPU for latest download progress'
                          }
                          className="inline-flex items-center gap-1 rounded-lg border border-hairline bg-surface px-2 py-1 text-[11px] font-medium text-secondary hover:border-brand hover:text-brand disabled:opacity-50 cursor-pointer"
                        >
                          <ArrowsClockwise
                            className={`h-3 w-3 ${logsRefreshingRemote ? 'animate-spin' : ''}`}
                          />
                          {isZh ? '拉取远端进度' : 'Sync GPU'}
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => {
                          const txt = renderedLogLines.join('\n');
                          if (!txt) return;
                          void navigator.clipboard.writeText(txt).then(() => {
                            onNotify('ok', isZh ? '日志已复制到剪贴板' : 'Logs copied.');
                          });
                        }}
                        className="inline-flex items-center gap-1 rounded-lg border border-hairline bg-surface px-2 py-1 text-[11px] font-medium text-secondary hover:text-ink cursor-pointer"
                      >
                        <Copy className="h-3 w-3" />
                        {isZh ? '复制' : 'Copy'}
                      </button>
                    </div>
                  </div>

                  <pre
                    ref={logBoxRef}
                    className="max-h-56 overflow-y-auto rounded-lg bg-[#0d1117] px-3 py-2.5 font-mono text-[10.5px] leading-relaxed text-[#d0d7de] whitespace-pre-wrap break-all select-text"
                  >
                    {renderedLogLines.length > 0
                      ? renderedLogLines.join('\n')
                      : isZh
                        ? '暂无日志。点击「按阶梯立即抢卡」后，将在此实时展示每档探测、ComfyUI 安装与模型下载进度。'
                        : 'No logs yet. Wake or hunt a GPU to stream live allocation and model download logs.'}
                  </pre>

                  {logsData && logsData.downloaded_assets.length > 0 && (
                    <div className="text-[10.5px] text-muted">
                      {isZh
                        ? `远端已缓存权重 (${logsData.downloaded_assets.length})：`
                        : `Cached on GPU (${logsData.downloaded_assets.length}): `}
                      <span className="font-mono">
                        {logsData.downloaded_assets.slice(0, 4).join(', ')}
                        {logsData.downloaded_assets.length > 4 ? ' ...' : ''}
                      </span>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {/* Account Selector */}
          <label className="block space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-secondary">
                {isZh ? '算力账号池' : 'Compute Account'}
              </span>
              {isHardwareLocked && (
                <span className="text-[11px] text-muted">
                  {isZh ? '休眠后可切换账号' : 'Sleep to switch'}
                </span>
              )}
            </div>
            {selectableAccounts.length === 0 ? (
              <div className="rounded-xl border border-warn/40 bg-warn/10 px-3 py-2 text-xs text-warn">
                {isZh
                  ? '暂无已激活的 GPU 常驻算力账号，请先在「算力平台」页面添加 Google Colab / RunPod / SSH 账号。'
                  : 'No active GPU account found. Connect Colab / RunPod / SSH in Compute Accounts first.'}
              </div>
            ) : (
              <select
                value={accountId}
                disabled={isHardwareLocked || !canManageEndpoints}
                onChange={(e) => handleAccountChange(e.target.value)}
                className="h-9 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-xs text-ink disabled:opacity-60 focus:border-brand focus:outline-none"
              >
                {selectableAccounts.map((a) => (
                  <option key={a.id} value={a.id}>
                    {a.label} ({a.provider} / {a.id})
                    {a.status !== 'active' ? ` — ${formatAccountStatus(a.status, locale)}` : ''}
                  </option>
                ))}
              </select>
            )}
          </label>

          {/* GPU Hunting Ladder Editor */}
          <HuntingLadderEditor
            locale={locale}
            availableAccelerators={availableGpus}
            supportsHighMem={supportsHighMem}
            tiers={tiers}
            onChangeTiers={setTiers}
            huntEnabled={huntEnabled}
            onChangeHuntEnabled={setHuntEnabled}
            huntMaxSeconds={huntMaxSeconds}
            onChangeHuntMaxSeconds={setHuntMaxSeconds}
            interTierCooldownSeconds={interTierCooldownSeconds}
            onChangeInterTierCooldownSeconds={setInterTierCooldownSeconds}
            roundBackoffSeconds={roundBackoffSeconds}
            onChangeRoundBackoffSeconds={setRoundBackoffSeconds}
            disabled={isHardwareLocked || !canManageEndpoints}
            activeAccelerator={runtime?.active_accelerator}
            readOnlyNotice={
              isZh
                ? '算力运行或蹲卡中，请先点击上方「立即休眠 / 取消蹲卡」后再调整抢卡顺序。'
                : 'Sleep or cancel hunting before modifying the GPU hunting ladder.'
            }
          />

          {/* High-RAM Offload Explanation */}
          <div className="flex items-start gap-2 rounded-xl border border-brand-border/60 bg-brand-soft/45 px-3 py-2.5 text-[11.5px] leading-relaxed text-secondary">
            <Info className="h-4 w-4 text-brand shrink-0 mt-0.5" />
            <div>
              <strong className="text-ink">
                {isZh
                  ? 'A100 (High-RAM) / L4 (High-RAM) 均可稳跑 MiniMax H3'
                  : 'A100 & L4 (High-RAM) run MiniMax H3 via ComfyUI Dynamic VRAM'}
              </strong>
              <p className="mt-0.5">
                {isZh
                  ? 'G4 (96GB) 运行原生 NVFP4 全量驻留；H100 / A100 (40GB) / L4 (24GB) 运行 INT8 并依托 ComfyUI Dynamic VRAM + High-RAM 顺序卸载（编码阶段结束后自动卸至主存），不会触发显存 OOM。'
                  : 'G4 (96GB) runs native NVFP4 fully resident; H100/A100/L4 run INT8 with ComfyUI Dynamic VRAM + High-RAM sequential offload without OOM.'}
              </p>
            </div>
          </div>

          {/* Daily CU Guardrail + Extended Idle Auto-Sleep */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <label className="block space-y-1">
              <span className="text-xs font-medium text-secondary">
                {isZh ? '每日 CU 护栏' : 'Daily CU Guardrail'}
              </span>
              <input
                type="number"
                min={1}
                max={500}
                step={5}
                disabled={!canManageEndpoints}
                value={maxDailyCu}
                onChange={(e) => setMaxDailyCu(Math.max(1, Math.min(500, Number(e.target.value) || 35)))}
                className="h-9 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-xs text-ink focus:border-brand focus:outline-none"
              />
            </label>
            <label className="block space-y-1">
              <span className="text-xs font-medium text-secondary">
                {isZh ? '空闲自动休眠（保卡时长）' : 'Idle Auto-Sleep'}
              </span>
              <select
                value={idleTtlSeconds}
                disabled={!canManageEndpoints}
                onChange={(e) => setIdleTtlSeconds(Number(e.target.value))}
                className="h-9 w-full rounded-xl border border-hairline bg-canvas px-2.5 text-xs text-ink focus:border-brand focus:outline-none"
              >
                {IDLE_SLEEP_OPTIONS.map((opt) => (
                  <option key={opt.seconds} value={opt.seconds}>
                    {isZh ? opt.zh : opt.en}
                  </option>
                ))}
              </select>
            </label>
          </div>

          {/* Optional Auto-Prewarm Model on Wake */}
          <div
            className={`rounded-xl border p-3.5 space-y-2.5 transition-colors ${
              prewarmModelId
                ? 'border-brand-border bg-brand-soft/20'
                : 'border-hairline bg-canvas'
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-ink">
                <Lightning className="h-4 w-4 text-brand" />
                <span>{isZh ? '开机自动预热模型（可选）' : 'Auto-Prewarm Model on Wake (Optional)'}</span>
              </div>
              {prewarmModelId && (
                <Badge tone="brand" mono={false}>
                  {isZh ? '抢卡即拉权重' : 'Auto-Pull'}
                </Badge>
              )}
            </div>
            <p className="text-[11px] leading-relaxed text-muted">
              {isZh
                ? '抢到 GPU（含定时开服）且 ComfyUI 就绪后，后台自动按卡型拉取选定模型权重（G4 拉 NVFP4，A100/H100/L4 拉 INT8；若落到不兼容卡型则自动跳过）。'
                : 'After acquiring a GPU (including scheduled wake), automatically pull the chosen model in the background using hardware-adaptive precision.'}
            </p>
            <select
              value={prewarmModelId}
              disabled={!canManageEndpoints}
              onChange={(e) => {
                const next = e.target.value;
                setPrewarmModelId(next);
                if (!next) setPrewarmLoadVram(false);
              }}
              className="h-9 w-full rounded-xl border border-hairline bg-surface px-2.5 text-xs text-ink focus:border-brand focus:outline-none disabled:opacity-60"
            >
              <option value="">
                {isZh ? '关闭 — 首次生图时按需拉取权重' : 'Off — Download on first generation'}
              </option>
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.display_name} ({m.weights_gib} GiB{m.source === 'custom' ? ` · ${isZh ? '自定义' : 'Custom'}` : ''})
                </option>
              ))}
            </select>
            {prewarmModelId && (
              <label className="flex items-start gap-2 pt-0.5 text-[11.5px] text-secondary cursor-pointer">
                <input
                  type="checkbox"
                  disabled={!canManageEndpoints}
                  checked={prewarmLoadVram}
                  onChange={(e) => setPrewarmLoadVram(e.target.checked)}
                  className="mt-0.5 rounded border-hairline accent-brand"
                />
                <span>
                  {isZh
                    ? '权重下完后同步预加载进 ComfyUI 显存/内存缓存（首张正式生图跳过冷加载；不勾选则只预下载到磁盘）'
                    : 'Also preload weights into ComfyUI memory cache after download (skip cold load on first prompt)'}
                </span>
              </label>
            )}
          </div>

          {/* Scheduled Service Creation (Asia/Singapore & Asia/Tokyo) */}
          <div
            className={`rounded-xl border p-3.5 space-y-3 transition-colors ${
              schedEnabled
                ? 'border-brand-border bg-brand-soft/25'
                : 'border-hairline bg-canvas'
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-ink">
                <Clock className="h-4 w-4 text-brand" />
                <span>{isZh ? '定时创建服务（错峰自动抢卡）' : 'Scheduled Auto-Wake'}</span>
              </div>
              <label className="inline-flex items-center gap-1.5 text-xs text-secondary cursor-pointer">
                <input
                  type="checkbox"
                  disabled={!canManageEndpoints}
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
                      disabled={!canManageEndpoints}
                      onChange={(e) => setSchedTz(e.target.value as StudioScheduleTimezone)}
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
                      disabled={!canManageEndpoints}
                      onChange={(e) => setSchedRepeat(e.target.value as StudioScheduleRepeat)}
                      className="h-8 w-full rounded-lg border border-hairline bg-surface px-2 text-xs text-ink focus:border-brand focus:outline-none"
                    >
                      <option value="daily">{isZh ? '每天定时' : 'Every day'}</option>
                      <option value="weekdays">{isZh ? '工作日（周一至周五）' : 'Weekdays (Mon–Fri)'}</option>
                      <option value="once">{isZh ? '单次预约' : 'One-time'}</option>
                    </select>
                  </label>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                  <label className="block space-y-1">
                    <span className="text-[11px] font-medium text-secondary">
                      {isZh ? `启动时间 (${tzCode})` : `Wake Time (${tzCode})`}
                    </span>
                    <input
                      type="time"
                      disabled={!canManageEndpoints}
                      value={schedTime}
                      onChange={(e) => setSchedTime(e.target.value)}
                      className="h-8 w-full rounded-lg border border-hairline bg-surface px-2.5 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                    />
                  </label>

                  {schedRepeat === 'once' ? (
                    <label className="block space-y-1">
                      <span className="text-[11px] font-medium text-secondary">
                        {isZh ? '预约日期' : 'Date'}
                      </span>
                      <input
                        type="date"
                        disabled={!canManageEndpoints}
                        value={schedDate}
                        onChange={(e) => setSchedDate(e.target.value)}
                        className="h-8 w-full rounded-lg border border-hairline bg-surface px-2.5 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                      />
                    </label>
                  ) : (
                    <label className="block space-y-1">
                      <span className="text-[11px] font-medium text-secondary">
                        {isZh ? '缺卡时行为' : 'If GPU Busy'}
                      </span>
                      <select
                        value={schedBehavior}
                        disabled={!canManageEndpoints}
                        onChange={(e) => setSchedBehavior(e.target.value as StudioScheduleBehavior)}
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
                  )}
                </div>

                {schedRepeat === 'once' && (
                  <label className="block space-y-1">
                    <span className="text-[11px] font-medium text-secondary">
                      {isZh ? '缺卡时行为' : 'If GPU Busy'}
                    </span>
                    <select
                      value={schedBehavior}
                      disabled={!canManageEndpoints}
                      onChange={(e) => setSchedBehavior(e.target.value as StudioScheduleBehavior)}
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
                )}

                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-[11px] text-muted">{isZh ? '常用时段：' : 'Quick:'}</span>
                  {[
                    { t: '06:30', zh: '06:30 错峰抢大卡', en: '06:30 Off-Peak' },
                    { t: '08:30', zh: '08:30 开工预热', en: '08:30 Morning' },
                    { t: '20:00', zh: '20:00 晚间创作', en: '20:00 Evening' },
                  ].map((q) => (
                    <button
                      key={q.t}
                      type="button"
                      disabled={!canManageEndpoints}
                      onClick={() => setSchedTime(q.t)}
                      className="rounded-lg border border-brand-border/70 bg-surface px-2 py-0.5 text-[11px] font-medium text-brand hover:bg-brand-soft cursor-pointer"
                    >
                      {isZh ? q.zh : q.en}
                    </button>
                  ))}
                </div>

                <p className="rounded-lg border border-hairline bg-surface px-2.5 py-2 text-[11px] text-secondary leading-relaxed">
                  {isZh
                    ? `到点 (${schedTime} ${tzCode}) 后将按上方抢卡阶梯自动创建服务；若热卡已在运行则自动跳过，且全程受每日 CU 护栏与空闲休眠保护。`
                    : `At ${schedTime} ${tzCode}, auto-wakes along your GPU ladder (skips if already warm; protected by CU guardrail).`}
                </p>
              </div>
            )}
          </div>

          {/* Global Telegram Notifications Card */}
          {canManageEndpoints && (
            <div
              className={`rounded-xl border transition-colors overflow-hidden ${
                tgEnabled ? 'border-brand-border bg-brand-soft/20' : 'border-hairline bg-canvas'
              }`}
            >
              <button
                type="button"
                onClick={() => setTgOpen((v) => !v)}
                className="flex w-full items-center justify-between gap-2 px-3.5 py-3 text-left hover:bg-subtle/50 transition-colors cursor-pointer"
              >
                <div className="flex items-center gap-1.5 text-xs font-semibold text-ink">
                  <BellRinging className="h-4 w-4 text-brand shrink-0" />
                  <span>{isZh ? 'Telegram 开机通知（全局）' : 'Telegram Alerts (Global)'}</span>
                  {tgEnabled && tgTokenConfigured && tgChatId && (
                    <Badge tone="ok" mono={false}>
                      {isZh ? '已开启' : 'Active'}
                    </Badge>
                  )}
                </div>
                {tgOpen ? (
                  <CaretDown className="h-3.5 w-3.5 text-muted shrink-0" />
                ) : (
                  <CaretRight className="h-3.5 w-3.5 text-muted shrink-0" />
                )}
              </button>

              {tgOpen && (
                <div className="border-t border-hairline/70 px-3.5 py-3 space-y-3">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] text-muted">
                      {isZh
                        ? '抢到 GPU、预热完成或蹲卡异常时自动推送到你的 Telegram（Token 以 AES-256-GCM 加密存 Vault）。'
                        : 'Push alerts to Telegram on GPU wake, prewarm completion, or errors (token encrypted in Vault).'}
                    </span>
                    <label className="inline-flex items-center gap-1.5 text-xs text-secondary shrink-0 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={tgEnabled}
                        onChange={(e) => setTgEnabled(e.target.checked)}
                        className="rounded border-hairline accent-brand"
                      />
                      <span>{isZh ? '启用' : 'On'}</span>
                    </label>
                  </div>

                  <div className="space-y-2">
                    <label className="block space-y-1">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="font-medium text-secondary">Bot Token</span>
                        {tgTokenConfigured && !tgClearToken && (
                          <span className="inline-flex items-center gap-1.5 font-mono text-[10.5px] text-ok">
                            {isZh ? `已加密保存 (${tgTokenHint || '****'})` : `Saved (${tgTokenHint || '****'})`}
                            <button
                              type="button"
                              onClick={() => {
                                setTgClearToken(true);
                                setTgBotTokenInput('');
                              }}
                              className="text-danger underline cursor-pointer"
                            >
                              {isZh ? '清除' : 'Clear'}
                            </button>
                          </span>
                        )}
                      </div>
                      <input
                        type="password"
                        autoComplete="off"
                        value={tgBotTokenInput}
                        onChange={(e) => {
                          setTgBotTokenInput(e.target.value);
                          if (e.target.value) setTgClearToken(false);
                        }}
                        placeholder={
                          tgTokenConfigured && !tgClearToken
                            ? isZh
                              ? '留空保持已保存的加密 Token，或粘贴新 Token 覆盖'
                              : 'Leave blank to keep saved token'
                            : '123456789:AAH...'
                        }
                        className="h-8 w-full rounded-lg border border-hairline bg-surface px-2.5 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                      />
                    </label>

                    <label className="block space-y-1">
                      <span className="text-[11px] font-medium text-secondary">
                        {isZh ? 'Chat ID（可向 @userinfobot 获取，或群组 -100...）' : 'Chat ID (numeric or @channel)'}
                      </span>
                      <input
                        type="text"
                        value={tgChatId}
                        onChange={(e) => setTgChatId(e.target.value)}
                        placeholder="123456789"
                        className="h-8 w-full rounded-lg border border-hairline bg-surface px-2.5 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                      />
                    </label>
                  </div>

                  <div className="grid grid-cols-2 gap-1.5 text-[11.5px] text-secondary">
                    <label className="inline-flex items-center gap-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={tgNotifyWarm}
                        onChange={(e) => setTgNotifyWarm(e.target.checked)}
                        className="rounded border-hairline accent-brand"
                      />
                      <span>{isZh ? '抢卡就绪' : 'GPU Warm'}</span>
                    </label>
                    <label className="inline-flex items-center gap-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={tgNotifyPrewarm}
                        onChange={(e) => setTgNotifyPrewarm(e.target.checked)}
                        className="rounded border-hairline accent-brand"
                      />
                      <span>{isZh ? '模型预热完成' : 'Prewarm Ready'}</span>
                    </label>
                    <label className="inline-flex items-center gap-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={tgNotifyError}
                        onChange={(e) => setTgNotifyError(e.target.checked)}
                        className="rounded border-hairline accent-brand"
                      />
                      <span>{isZh ? '蹲卡超时 / 异常' : 'Timeout / Error'}</span>
                    </label>
                    <label className="inline-flex items-center gap-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={tgNotifySleep}
                        onChange={(e) => setTgNotifySleep(e.target.checked)}
                        className="rounded border-hairline accent-brand"
                      />
                      <span>{isZh ? '自动休眠归零' : 'Idle Sleep'}</span>
                    </label>
                  </div>

                  <div className="flex flex-wrap items-center gap-2 pt-0.5">
                    <Button
                      variant="primary"
                      size="sm"
                      disabled={tgSaving}
                      onClick={() => void handleSaveTelegram()}
                    >
                      {tgSaving && <CircleNotch className="h-3.5 w-3.5 animate-spin" />}
                      {isZh ? '保存通知配置' : 'Save Alerts'}
                    </Button>
                    <Button
                      variant="secondary"
                      size="sm"
                      disabled={tgTesting || tgSaving}
                      onClick={() => void handleTestTelegram()}
                    >
                      {tgTesting ? (
                        <CircleNotch className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <PaperPlaneTilt className="h-3.5 w-3.5" />
                      )}
                      {isZh ? '发送测试消息' : 'Send Test'}
                    </Button>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between gap-2 px-5 py-3.5 border-t border-hairline bg-surface shrink-0">
          <span className="text-[11px] text-muted">
            {isZh ? '保存后画廊与模型库保持不变' : 'Gallery & models stay intact'}
          </span>
          <div className="flex items-center gap-2">
            <Button variant="secondary" size="sm" disabled={saving} onClick={onClose}>
              {isZh ? '取消' : 'Cancel'}
            </Button>
            {canManageEndpoints && (
              <Button
                variant="primary"
                size="sm"
                disabled={saving || gpuAccounts.length === 0}
                onClick={() => void handleSave()}
              >
                {saving && <CircleNotch className="h-3.5 w-3.5 animate-spin" />}
                {isZh ? '保存算力配置' : 'Save Engine'}
              </Button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

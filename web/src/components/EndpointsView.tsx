import {
  ArrowLeft,
  Check,
  CheckCircle,
  Clock,
  Code,
  Copy,
  Globe,
  Lightning,
  MagnifyingGlass,
  MoonStars,
  PencilSimple,
  Play,
  Plus,
  SlidersHorizontal,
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
  type LlamaCppEngineConfig,
  type ModelEndpointRecord,
  type ProviderInfo,
} from '../lib/api';
import {
  formatEndpointPauseReason,
  formatEndpointState,
  type Locale,
} from '../lib/i18n';
import { AdoptColabSessionModal } from './AdoptColabSessionModal';
import { ModelBrandLogo, resolveLogoKeyForModelId } from './ModelBrandLogo';
import { formatEst15MinCu, type EndpointPrefill } from './QuickStartView';
import { EndpointLiveLogsPanel } from './endpoints/EndpointLiveLogsPanel';
import { EndpointRuntimeDrawer } from './endpoints/EndpointRuntimeDrawer';
import { EndpointWorkbench } from './endpoints/EndpointWorkbench';
import {
  ALL_ENDPOINT_PRESETS,
  buildIntegrationCode,
  copyToClipboard,
  endpointTone,
  formatShortFileName,
  formatUnifiedSleepShort,
  getEffectiveMaxModelLen,
  protocolLabel,
  protocolPath,
  type CapabilityKind,
  type CodeLang,
  type EndpointPresetItem,
} from './endpoints/endpointHelpers';
import {
  Pagination,
  TABLE_PAGE_SIZES,
  useClientPagination,
} from './ui/Pagination';
import { Badge, Button, Card, EmptyState, ErrorNotice } from './ui/primitives';

type PageTab = 'create' | 'list';

const MODAL_MODEL_PAGE_SIZES = [8, 12] as const;

interface EndpointsViewProps {
  client: ApiClient;
  locale: Locale;
  hasAdminScope: boolean;
  isAdmin?: boolean;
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
  isAdmin,
  accounts,
  providers,
  endpoints,
  prefill,
  onConsumePrefill,
  isLoading,
  onNotify,
  onRefresh,
}) => {
  const isZh = locale === 'zh';
  const effectiveIsAdmin = isAdmin ?? hasAdminScope;

  const [activeTab, setActiveTab] = useState<PageTab>('create');
  const [playgroundEpId, setPlaygroundEpId] = useState<string | null>(null);
  const [lastCreatedEp, setLastCreatedEp] = useState<ModelEndpointRecord | null>(null);

  // Runtime operations & edit drawer state
  const [drawerEpId, setDrawerEpId] = useState<string | null>(null);
  const [drawerInitialSection, setDrawerInitialSection] = useState<'status' | 'edit'>('status');
  const [adoptTargetEp, setAdoptTargetEp] = useState<ModelEndpointRecord | null>(null);

  // Verified preset picker modal state
  const [modelModalOpen, setModelModalOpen] = useState(false);
  const [selectedPreset, setSelectedPreset] = useState<EndpointPresetItem | null>(null);
  const [presetCapFilter, setPresetCapFilter] = useState<'all' | CapabilityKind>('all');
  const [presetSearch, setPresetSearch] = useState('');
  const modalSearchRef = useRef<HTMLInputElement | null>(null);

  // Per-endpoint async busy state & delete confirm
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
  const [testMaxTokens, setTestMaxTokens] = useState<number>(1024);
  const [testDisableThinking, setTestDisableThinking] = useState<boolean>(false);
  const [testParsedChat, setTestParsedChat] = useState<{
    content: string;
    reasoning: string | null;
    finishReason: string | null;
  } | null>(null);
  const [testOutput, setTestOutput] = useState<string | null>(null);
  const [testError, setTestError] = useState<string | null>(null);
  const [codeLang, setCodeLang] = useState<CodeLang>('python');
  const [copiedTarget, setCopiedTarget] = useState<'baseUrl' | 'model' | 'url' | 'code' | null>(null);

  // Switch to create workbench automatically when QuickStart sends a prefill
  useEffect(() => {
    if (!prefill) return;
    setActiveTab('create');
    setPlaygroundEpId(null);
  }, [prefill]);

  // Focus preset modal search on open & dismiss on Escape
  useEffect(() => {
    if (modelModalOpen) {
      window.setTimeout(() => modalSearchRef.current?.focus(), 40);
    }
  }, [modelModalOpen]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setModelModalOpen(false);
        setConfirmDeleteId(null);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const origin =
    typeof window !== 'undefined' && window.location?.origin
      ? window.location.origin
      : 'http://127.0.0.1:8199';

  const activePlaygroundEp = useMemo<ModelEndpointRecord | null>(() => {
    if (!playgroundEpId) return null;
    const live = endpoints.find((e) => e.id === playgroundEpId);
    if (live) return live;
    if (lastCreatedEp && lastCreatedEp.id === playgroundEpId) return lastCreatedEp;
    return null;
  }, [endpoints, playgroundEpId, lastCreatedEp]);

  const activeDrawerEp = useMemo<ModelEndpointRecord | null>(() => {
    if (!drawerEpId) return null;
    const live = endpoints.find((e) => e.id === drawerEpId);
    if (live) return live;
    if (lastCreatedEp && lastCreatedEp.id === drawerEpId) return lastCreatedEp;
    return null;
  }, [endpoints, drawerEpId, lastCreatedEp]);

  const openRuntimeDrawer = (ep: ModelEndpointRecord, section: 'status' | 'edit' = 'status') => {
    setLastCreatedEp((prev) => (prev?.id === ep.id ? ep : prev));
    setDrawerInitialSection(section);
    setDrawerEpId(ep.id);
  };

  const openPlaygroundFor = (ep: ModelEndpointRecord) => {
    playgroundSeqRef.current += 1;
    setPlaygroundEpId(ep.id);
    setLastCreatedEp(ep);
    setTesting(false);
    setTestOutput(null);
    setTestParsedChat(null);
    setTestError(null);
    setCodeLang(ep.capability === 'llm' ? 'plugin' : 'python');
    if (ep.capability === 'embedding') {
      setTestInput('Linux kernel epoll event loop optimization');
    } else if (ep.capability === 'rerank') {
      setTestInput('Linux epoll tuning');
      setTestDocs(
        'Cooking pasta recipe\nLinux kernel epoll tuning guide\nNginx worker connections'
      );
    } else {
      setTestInput(
        isZh
          ? '用三句话解释为什么按需休眠与阶梯抢卡适合开源大模型 API 部署。'
          : 'In 3 sentences, explain why GPU hunting and idle auto-sleep fit open-source LLM APIs.'
      );
    }
    setActiveTab('create');
  };

  const copyText = (text: string, which: 'baseUrl' | 'model' | 'url' | 'code') => {
    void copyToClipboard(text).then((ok) => {
      if (ok) {
        setCopiedTarget(which);
        window.setTimeout(() => {
          setCopiedTarget((cur) => (cur === which ? null : cur));
        }, 1800);
      } else {
        onNotify(
          'danger',
          isZh
            ? '无法写入剪贴板（浏览器权限受限或非安全上下文）'
            : 'Clipboard write failed or unavailable.'
        );
      }
    });
  };

  const handleCreated = async (created: ModelEndpointRecord, autoWake: boolean) => {
    let latest = created;
    if (autoWake) {
      try {
        latest = await client.wakeEndpoint(created.id, { wait: false });
        onNotify(
          'ok',
          latest.state === 'hunting'
            ? isZh
              ? `端点 ${created.id} 已创建并进入后台蹲卡（0 CU），下方实时日志将持续更新`
              : `Endpoint ${created.id} created and hunting in background (0 CU).`
            : isZh
              ? `端点 ${created.id} 已创建并派发异步抢卡启动，可在下方实时日志观察进度`
              : `Endpoint ${created.id} created and wake dispatched. Watch live logs below.`
        );
      } catch (err) {
        // Distinguish authoritative 4xx guard rejection vs ambiguous transport/timeout/5xx failure.
        const fresh = await client
          .listEndpoints()
          .then((rows) => rows.find((item) => item.id === created.id) ?? null)
          .catch(() => null);
        if (fresh) latest = fresh;
        const confirmedSleeping =
          fresh !== null
            ? fresh.state === 'sleeping'
            : err instanceof ApiError && err.status >= 400 && err.status < 500;
        const errMsg = err instanceof Error ? err.message : String(err);
        onNotify(
          'danger',
          confirmedSleeping
            ? isZh
              ? `端点 ${created.id} 已创建（休眠 0 CU），但立即抢卡被拦截：${errMsg}`
              : `Endpoint ${created.id} created (sleeping, 0 CU), but wake was rejected: ${errMsg}`
            : isZh
              ? `端点 ${created.id} 已创建，但异步抢卡派发状态未知（${errMsg}）；请核对下方实时状态与日志，切勿假设 0 CU 休眠。`
              : `Endpoint ${created.id} created, but wake dispatch outcome is unknown (${errMsg}); verify live status/logs below before assuming 0 CU sleep.`
        );
      }
    } else {
      onNotify(
        'ok',
        isZh
          ? `端点 ${created.id} 已创建（默认休眠 0 CU），可随时抢卡启动、试跑或复制代码`
          : `Endpoint ${created.id} created (sleeping, 0 CU). Ready to wake, test, or integrate.`
      );
    }
    setLastCreatedEp(latest);
    await onRefresh();
    openPlaygroundFor(latest);
  };

  const handleWake = async (ep: ModelEndpointRecord, openDrawerOnDispatch = false) => {
    setEndpointBusy(ep.id, true);
    try {
      const updated = await client.wakeEndpoint(ep.id, { wait: false });
      if (lastCreatedEp?.id === ep.id) setLastCreatedEp(updated);
      onNotify(
        'ok',
        updated.state === 'hunting'
          ? isZh
            ? `端点 ${ep.id} 已进入 0 CU 后台蹲卡`
            : `Endpoint ${ep.id} entered 0 CU background hunting`
          : isZh
            ? `已派发 ${ep.id} 抢卡启动任务，可通过实时日志追踪进度`
            : `Async wake dispatched for ${ep.id}. Track progress in live logs.`
      );
      await onRefresh();
      if (openDrawerOnDispatch) {
        openRuntimeDrawer(updated, 'status');
      }
    } catch (err) {
      await onRefresh();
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
        ep.state === 'hunting'
          ? isZh
            ? `已取消 ${ep.id} 后台蹲卡（0 CU）`
            : `Cancelled GPU hunt for ${ep.id} (0 CU)`
          : ep.state === 'warming'
            ? isZh
              ? `已中止 ${ep.id} 启动并释放（0 CU）`
              : `Aborted wake for ${ep.id} (0 CU)`
            : isZh
              ? `端点 ${ep.id} 已休眠释放（0 CU）`
              : `Endpoint ${ep.id} slept (0 CU)`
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
      if (drawerEpId === ep.id) {
        setDrawerEpId(null);
      }
      onNotify('ok', isZh ? `已删除端点 ${ep.id}` : `Deleted endpoint ${ep.id}`);
      await onRefresh();
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setEndpointBusy(ep.id, false);
    }
  };

  const handleAcknowledgeStopped = async (ep: ModelEndpointRecord) => {
    setEndpointBusy(ep.id, true);
    try {
      const updated = await client.acknowledgeEndpointStopped(
        ep.id,
        'Confirmed absent in provider console from Endpoints view'
      );
      if (lastCreatedEp?.id === ep.id) setLastCreatedEp(updated);
      await onRefresh();
      onNotify(
        'ok',
        isZh
          ? `已确认停机，端点 ${ep.id} 恢复为休眠 (0 CU)`
          : `Confirmed stopped — ${ep.id} restored to sleeping (0 CU)`
      );
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setEndpointBusy(ep.id, false);
    }
  };

  const handleUnfreezeAccount = async (accountIdToUnfreeze: string, epIdForBusy: string) => {
    setEndpointBusy(epIdForBusy, true);
    try {
      await client.unfreezeAccount(accountIdToUnfreeze);
      await onRefresh();
      onNotify(
        'ok',
        isZh
          ? `账号 ${accountIdToUnfreeze} 已解冻恢复`
          : `Account ${accountIdToUnfreeze} unfrozen`
      );
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setEndpointBusy(epIdForBusy, false);
    }
  };

  const handleRunPlayground = async () => {
    if (!activePlaygroundEp) return;
    const seq = ++playgroundSeqRef.current;
    const targetEp = activePlaygroundEp;
    setTesting(true);
    setTestError(null);
    setTestOutput(null);
    setTestParsedChat(null);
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
        const chatRes = await client.invokeEndpointChat(targetEp.id, testInput, testMaxTokens, {
          enableThinking: testDisableThinking ? false : undefined,
        });
        res = chatRes;
        const c0 = chatRes.choices?.[0];
        if (c0) {
          setTestParsedChat({
            content: c0.message?.content ?? '',
            reasoning: c0.message?.reasoning_content ?? null,
            finishReason: c0.finish_reason ?? null,
          });
        }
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
          isZh
            ? retrySec !== null
              ? `端点正在排空释放 GPU，请等待约 ${retrySec} 秒后重试（${msg}）`
              : `端点正在排空释放 GPU，请稍候重试（${msg}）`
            : retrySec !== null
              ? `Endpoint is draining GPU; retry after ~${retrySec}s (${msg})`
              : `Endpoint is draining GPU; retry shortly (${msg})`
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

  // Preset modal filtering & pagination
  const presetCapCounts = useMemo(() => {
    const counts = { all: ALL_ENDPOINT_PRESETS.length, embedding: 0, rerank: 0, llm: 0, image: 0, audio: 0 };
    for (const p of ALL_ENDPOINT_PRESETS) {
      counts[p.capability] += 1;
    }
    return counts;
  }, []);

  const filteredPresets = useMemo(() => {
    const q = presetSearch.trim().toLowerCase();
    return ALL_ENDPOINT_PRESETS.filter((p) => {
      if (presetCapFilter !== 'all' && p.capability !== presetCapFilter) return false;
      if (!q) return true;
      return (
        p.shortName.toLowerCase().includes(q) ||
        p.model_name.toLowerCase().includes(q) ||
        p.vendor.toLowerCase().includes(q) ||
        p.descZh.toLowerCase().includes(q) ||
        p.descEn.toLowerCase().includes(q)
      );
    });
  }, [presetCapFilter, presetSearch]);

  const modalPagination = useClientPagination(
    filteredPresets,
    8,
    MODAL_MODEL_PAGE_SIZES,
    `${presetCapFilter}|${presetSearch}`
  );
  const endpointsPagination = useClientPagination(endpoints, 10, TABLE_PAGE_SIZES);

  const activeCount = endpoints.filter(
    (e) => e.state === 'warm' || e.state === 'hunting' || e.state === 'warming'
  ).length;

  return (
    <div className="space-y-5 animate-panel" data-testid="endpoints-e04-root">
      {/* Top Editorial Header + Segmented View Switch */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="space-y-1 min-w-0">
          <h1 className="text-[22px] sm:text-[24px] font-semibold tracking-tight text-ink">
            {activeTab === 'list'
              ? isZh
                ? '我的模型端点'
                : 'My Model Endpoints'
              : activePlaygroundEp
                ? isZh
                  ? '端点工作台 · 实时日志、试跑与接入'
                  : 'Endpoint Live Console · Logs, Test & Integration'
                : isZh
                  ? '部署模型 API 端点工作台'
                  : 'Model Endpoints Deployment Workbench'}
          </h1>
          <p className="text-sm text-muted">
            {activeTab === 'list'
              ? isZh
                ? '支持阶梯自动抢卡、混合显存自适应上下文、统一保卡休眠与实时部署日志流，兼容 OpenAI / Cohere 标准接口'
                : 'Unified GPU hunting ladder, adaptive VRAM context clamping, keep-GPU sleep, and live deploy logs'
              : activePlaygroundEp
                ? isZh
                  ? '查看实时抢卡与引擎启动日志、发送真实测试请求，或一键复制 OpenAI Base URL 与接入代码'
                  : 'Stream live hunting & engine logs, send test calls, or copy OpenAI-compatible integration snippets'
                : isZh
                  ? '粘贴任意 Hugging Face 模型 ID 或链接，单次探测全卡显存兼容矩阵，自由编排抢卡阶梯、休眠保卡与每日 CU 护栏'
                  : 'Paste any Hugging Face model ID or URL for single-probe multi-GPU preflight, hunting ladder, and dynamic CU guardrails'}
          </p>
        </div>

        {/* Segmented Switch: Workbench | My Endpoints (N) */}
        <div
          className="inline-flex items-center gap-1 rounded-2xl border border-hairline bg-surface p-1 shadow-xs"
          role="tablist"
          aria-label={isZh ? '端点视图切换' : 'Endpoint view switch'}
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
            <span>{isZh ? '新建端点' : 'New Endpoint'}</span>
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
            <span>{isZh ? '我的端点' : 'My Endpoints'}</span>
            <span
              className={`inline-flex h-5 min-w-5 items-center justify-center rounded-full px-1.5 font-mono text-xs tabular ${
                activeTab === 'list' ? 'bg-brand text-white' : 'bg-subtle text-secondary'
              }`}
            >
              {endpoints.length}
            </span>
          </button>
        </div>
      </div>

      {/* =====================================================================
          TAB 1A: TWO-COLUMN STRUCTURED DEPLOYMENT WORKBENCH
          (Kept mounted while hidden so switching tabs preserves form draft state)
         ===================================================================== */}
      <div className={activeTab === 'create' && !activePlaygroundEp ? undefined : 'hidden'}>
        <EndpointWorkbench
          client={client}
          locale={locale}
          hasAdminScope={hasAdminScope}
          active={activeTab === 'create' && !activePlaygroundEp}
          accounts={accounts}
          providers={providers}
          endpoints={endpoints}
          prefill={prefill}
          onConsumePrefill={onConsumePrefill}
          selectedPreset={selectedPreset}
          onConsumeSelectedPreset={() => setSelectedPreset(null)}
          onOpenPresetModal={() => setModelModalOpen(true)}
          onNotify={onNotify}
          onCreated={handleCreated}
        />
      </div>

      {/* =====================================================================
          TAB 1B: STEP 2 — LIVE LOGS, ASYNC WAKE, PLAYGROUND & INTEGRATION CODE
         ===================================================================== */}
      {activeTab === 'create' && activePlaygroundEp && (() => {
        const ep = activePlaygroundEp;
        const backingAcc = accounts.find((a) => a.id === ep.account_id) ?? null;
        const isFrozen = backingAcc?.status === 'frozen';
        const isAccountInactive = Boolean(backingAcc && backingAcc.status !== 'active');
        const effectiveCtx = getEffectiveMaxModelLen(ep);
        const isCtxClamped =
          effectiveCtx !== null && ep.max_model_len != null && effectiveCtx < ep.max_model_len;
        const needsRecovery = ep.state === 'error' || ep.state === 'stopping' || isFrozen;

        return (
          <div className="space-y-4 animate-panel" data-testid="ep-step2-playground">
            {/* Top Summary & Power Control Strip */}
            <Card className="p-4 sm:p-5 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-3 min-w-0">
                  <ModelBrandLogo
                    logoKey={resolveLogoKeyForModelId(ep.model_name)}
                    size="md"
                    active={ep.state === 'warm'}
                  />
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono text-base font-semibold text-ink">{ep.id}</span>
                      <Badge tone="brand" mono={false}>
                        {protocolLabel(ep.capability, locale)}
                      </Badge>
                      <Badge tone={endpointTone(ep.state)} mono={false}>
                        {formatEndpointState(ep.state, locale)}
                      </Badge>
                      {ep.adopted_external && (
                        <Badge tone="brand" mono={false}>
                          {isZh ? '外部接管' : 'Adopted'}
                        </Badge>
                      )}
                      {ep.lifecycle_mode !== 'always_on' &&
                        (ep.pause_reason === 'anti_abuse_guard' ||
                          ep.pause_reason === 'hunt_rate_limited') && (
                          <Badge
                            tone={ep.pause_reason === 'anti_abuse_guard' ? 'danger' : 'warn'}
                            mono={false}
                          >
                            {formatEndpointPauseReason(ep.pause_reason, locale)}
                          </Badge>
                        )}
                      {isCtxClamped && (
                        <Badge tone="brand">
                          {isZh
                            ? `自适应 ctx ${ep.max_model_len} → ${effectiveCtx}`
                            : `ctx ${ep.max_model_len} → ${effectiveCtx}`}
                        </Badge>
                      )}
                      {ep.lifecycle_mode === 'always_on' && (
                        <Badge tone={ep.keep_warm_active ? 'ok' : 'warn'} mono={false}>
                          {ep.keep_warm_active
                            ? (ep.rewake_attempts ?? 0) > 0 && ep.state !== 'warm'
                              ? isZh
                                ? `常驻自愈重试 (${ep.rewake_attempts ?? 0}/3)`
                                : `Self-healing (${ep.rewake_attempts ?? 0}/3)`
                              : isZh
                                ? '24h 常驻保活'
                                : 'Always-On Active'
                            : formatEndpointPauseReason(ep.pause_reason, locale) ||
                              (isZh ? '常驻已暂停' : 'Paused')}
                        </Badge>
                      )}
                      {ep.health_failures > 0 && (
                        <Badge tone="danger" mono={false}>
                          {isZh ? `失败 ${ep.health_failures} 次` : `${ep.health_failures} failures`}
                        </Badge>
                      )}
                    </div>
                    <div className="mt-0.5 font-mono text-xs text-muted truncate">
                      {ep.model_name} · {ep.active_accelerator || ep.accelerator}
                      {ep.active_high_mem ? '(HM)' : ''}
                      {effectiveCtx ? ` · ctx ${effectiveCtx}` : ''} ·{' '}
                      {formatUnifiedSleepShort(ep, locale)} · {ep.daily_estimated_cu.toFixed(2)}/
                      {ep.max_daily_cu.toFixed(1)} CU
                    </div>
                    {ep.state === 'hunting' && ep.hunting_status_detail && (
                      <div className="mt-1 font-mono text-xs text-warn truncate">
                        {ep.hunting_status_detail}
                        {ep.hunting_attempts ? ` (#${ep.hunting_attempts})` : ''}
                      </div>
                    )}
                    {ep.last_error && (
                      <div className="mt-1 flex items-center gap-1.5 text-xs text-danger">
                        <WarningCircle className="h-3.5 w-3.5 shrink-0" />
                        <span className="truncate">{ep.last_error}</span>
                      </div>
                    )}
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  {hasAdminScope &&
                    (ep.state === 'sleeping' ||
                      ep.state === 'hunting' ||
                      (ep.state === 'error' && !ep.provider_runtime_id)) &&
                    (!backingAcc || backingAcc.provider === 'colab') &&
                    !isAccountInactive && (
                      <Button
                        variant="secondary"
                        size="sm"
                        data-testid="ep-playground-adopt-btn"
                        disabled={isEndpointBusy(ep.id)}
                        onClick={() => setAdoptTargetEp(ep)}
                      >
                        <Globe className="h-3.5 w-3.5 text-brand" />
                        {isZh ? '接管浏览器卡' : 'Adopt Browser GPU'}
                      </Button>
                    )}

                  {hasAdminScope && (
                    <Button
                      variant="secondary"
                      size="sm"
                      data-testid="ep-playground-edit-btn"
                      onClick={() => openRuntimeDrawer(ep, 'edit')}
                    >
                      <PencilSimple className="h-3.5 w-3.5" />
                      {isZh ? '编辑配置' : 'Edit Config'}
                    </Button>
                  )}

                  {ep.state === 'draining' || ep.state === 'stopping' ? (
                    <Button variant="secondary" size="sm" disabled>
                      <MoonStars className="h-3.5 w-3.5" />
                      {ep.state === 'draining'
                        ? isZh
                          ? '排空释放中…'
                          : 'Draining…'
                        : isZh
                          ? '正在释放…'
                          : 'Stopping…'}
                    </Button>
                  ) : ep.state === 'warm' || ep.state === 'hunting' || ep.state === 'warming' ? (
                    <Button
                      variant="secondary"
                      size="sm"
                      disabled={isEndpointBusy(ep.id) || !hasAdminScope}
                      onClick={() => void handleSleep(ep)}
                    >
                      <MoonStars className="h-3.5 w-3.5" />
                      {ep.state === 'hunting'
                        ? isZh
                          ? '取消蹲卡 (0 CU)'
                          : 'Cancel Hunt (0 CU)'
                        : ep.state === 'warming'
                          ? isZh
                            ? '取消启动 (0 CU)'
                            : 'Abort Wake (0 CU)'
                          : ep.lifecycle_mode === 'always_on'
                            ? isZh
                              ? '暂停常驻 (0 CU)'
                              : 'Pause Always-On'
                            : isZh
                              ? '立即休眠 (0 CU)'
                              : 'Sleep (0 CU)'}
                    </Button>
                  ) : (
                    <Button
                      variant="primary"
                      size="sm"
                      disabled={isEndpointBusy(ep.id) || ep.state === 'error' || isAccountInactive}
                      onClick={() => void handleWake(ep, false)}
                    >
                      <Play className="h-3.5 w-3.5" weight="fill" />
                      {ep.hunting_config?.enabled
                        ? isZh
                          ? '按阶梯抢卡启动'
                          : 'Hunt GPU Now'
                        : isZh
                          ? '异步预热唤醒'
                          : 'Wake Now'}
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
                      setTestParsedChat(null);
                      setTestError(null);
                    }}
                  >
                    <ArrowLeft className="h-3.5 w-3.5" />
                    {isZh ? '再建一个端点' : 'Create Another'}
                  </Button>
                </div>
              </div>

              {/* Fail-Closed Recovery Banner inside Step 2 */}
              {needsRecovery && (
                <div className="rounded-xl border border-danger/40 bg-danger-soft/55 px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs text-danger">
                  <span>
                    {isZh
                      ? '安全防漏计费保护已触发：确认算力控制台无残留实例后，可一键恢复休眠或解冻账号。'
                      : 'Fail-closed guard active: confirm no leftover instance in provider console to recover.'}
                  </span>
                  {effectiveIsAdmin ? (
                    <div className="flex flex-wrap items-center gap-2">
                      {(ep.state === 'error' || ep.state === 'stopping') && (
                        <Button
                          variant="secondary"
                          size="sm"
                          disabled={isEndpointBusy(ep.id)}
                          onClick={() => void handleAcknowledgeStopped(ep)}
                        >
                          {isZh ? '确认已停机并恢复' : 'Confirm Stopped & Recover'}
                        </Button>
                      )}
                      {isFrozen && backingAcc && (
                        <Button
                          variant="secondary"
                          size="sm"
                          disabled={isEndpointBusy(ep.id)}
                          onClick={() => void handleUnfreezeAccount(backingAcc.id, ep.id)}
                        >
                          {isZh ? `解冻账号 (${backingAcc.id})` : `Unfreeze (${backingAcc.id})`}
                        </Button>
                      )}
                    </div>
                  ) : (
                    <span className="text-[11px] font-medium text-danger/85">
                      {isZh ? '需管理员 (admin) 权限执行核查恢复' : 'Requires admin scope for recovery'}
                    </span>
                  )}
                </div>
              )}
            </Card>

            {/* Live Deploy & Hunting Logs Stream */}
            <EndpointLiveLogsPanel
              client={client}
              endpoint={ep}
              locale={locale}
              defaultOpen={
                ep.state === 'hunting' || ep.state === 'warming' || ep.state === 'error'
              }
              onNotify={onNotify}
            />

            {/* Two-Column Stage: Left Live Test | Right Copyable Code */}
            {ep.capability === 'audio' ? (
              <div className="grid gap-5 lg:grid-cols-2">
                {(['stem-fission', 'cleaninvert'] as const).map((model) => {
                  const url = `${origin}/api/v1/endpoints/${ep.id}/audio/${model}`;
                  const command = `curl -fS "${url}" -H "Authorization: Bearer $GPU_BOATS_API_KEY" -H "Content-Type: audio/wav" --data-binary @input.wav -o ${model}.wav`;
                  const target = model === 'stem-fission' ? 'url' : 'code';
                  return (
                    <Card key={model} className="p-5 space-y-3 min-w-0">
                      <h2 className="font-semibold text-ink">
                        {model === 'stem-fission' ? 'Stem Fission v1-Large · highest · BF16' : 'BS-RoFormer CleanInvert V1 · FP32'}
                      </h2>
                      <p className="text-sm text-secondary">
                        {isZh ? '立体声 WAV 输入，按原采样率及帧数输出 32 位浮点 WAV。' : 'Stereo WAV in, float32 WAV out at the original rate and length.'}
                      </p>
                      <code className="block break-all rounded-xl bg-canvas p-3 text-xs">POST {url}</code>
                      <Button variant="secondary" size="sm" onClick={() => copyText(command, target)}>
                        <Copy className="h-4 w-4" />
                        {copiedTarget === target ? (isZh ? '已复制' : 'Copied') : (isZh ? '复制 cURL' : 'Copy cURL')}
                      </Button>
                    </Card>
                  );
                })}
              </div>
            ) : (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
              {/* Left: Live Test Console */}
              <Card className="lg:col-span-6 p-5 space-y-4">
                <div className="flex items-center justify-between gap-2 border-b border-hairline pb-3">
                  <div className="flex items-center gap-2">
                    <TerminalWindow className="h-4 w-4 text-brand" weight="duotone" />
                    <h2 className="text-[15px] font-semibold text-ink">
                      {isZh ? '原地在线试跑' : 'Live Test Request'}
                    </h2>
                  </div>
                  <span className="font-mono text-xs text-muted">
                    POST /{protocolPath(ep.capability)}
                  </span>
                </div>

                <label className="block space-y-1.5">
                  <span className="text-[13px] font-medium text-secondary">
                    {ep.capability === 'rerank'
                      ? isZh
                        ? '检索词 (Query)'
                        : 'Query'
                      : ep.capability === 'embedding'
                        ? isZh
                          ? '待向量化文本 (Input)'
                          : 'Input Text'
                        : isZh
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

                {ep.capability === 'rerank' && (
                  <label className="block space-y-1.5">
                    <span className="text-[13px] font-medium text-secondary">
                      {isZh ? '候选文档（每行一条）' : 'Documents (one per line)'}
                    </span>
                    <textarea
                      rows={3}
                      value={testDocs}
                      onChange={(e) => setTestDocs(e.target.value)}
                      className="w-full rounded-xl border border-hairline bg-canvas p-3 font-mono text-[13px] text-ink focus:border-brand focus:bg-surface focus:outline-none"
                    />
                  </label>
                )}

                {ep.capability === 'llm' && (
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-secondary">
                    <label className="inline-flex items-center gap-1.5">
                      <span>max_tokens</span>
                      <select
                        value={testMaxTokens}
                        onChange={(e) => setTestMaxTokens(Number(e.target.value))}
                        className="h-7 rounded-lg border border-hairline bg-canvas px-2 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                      >
                        {[256, 512, 1024, 2048, 4096].map((n) => (
                          <option key={n} value={n}>
                            {n}
                          </option>
                        ))}
                      </select>
                    </label>
                    <label className="inline-flex items-center gap-1.5 cursor-pointer select-none">
                      <input
                        type="checkbox"
                        checked={testDisableThinking}
                        onChange={(e) => setTestDisableThinking(e.target.checked)}
                        className="h-3.5 w-3.5 rounded border-hairline accent-brand cursor-pointer"
                      />
                      <span>
                        {isZh ? '关闭思考 (enable_thinking=false)' : 'Disable thinking'}
                      </span>
                    </label>
                  </div>
                )}

                <Button
                  variant="primary"
                  data-testid="playground-send-btn"
                  disabled={
                    testing ||
                    ep.state === 'draining' ||
                    ep.state === 'stopping' ||
                    ep.capability === 'image'
                  }
                  onClick={() => void handleRunPlayground()}
                  className="w-full"
                >
                  <Play className="h-4 w-4" />
                  {ep.state === 'draining'
                    ? isZh
                      ? '端点正在排空释放 GPU，请稍后再试…'
                      : 'Endpoint draining GPU; retry shortly…'
                    : ep.state === 'stopping'
                      ? isZh
                        ? '端点正在停止释放…'
                        : 'Endpoint stopping…'
                      : testing
                        ? isZh
                          ? '正在发送请求（如处于休眠将自动拉起）…'
                          : 'Sending (auto-waking if sleeping)…'
                        : isZh
                          ? '发一条测试请求'
                          : 'Send Test Request'}
                </Button>

                {testError && (
                  <ErrorNotice
                    title={isZh ? '调用失败' : 'Request Failed'}
                    message={testError}
                  />
                )}

                {testOutput ? (
                  <div className="space-y-2">
                    <div className="flex items-center justify-between text-xs text-ok font-medium">
                      <span className="inline-flex items-center gap-1">
                        <CheckCircle className="h-3.5 w-3.5" weight="fill" />
                        {isZh ? 'HTTP 200 · 返回结果' : 'HTTP 200 · Response'}
                      </span>
                      {testParsedChat?.finishReason === 'length' && (
                        <span className="text-[11px] font-normal text-warn">
                          {isZh
                            ? '达到 max_tokens 上限被截断，可调大上方 max_tokens'
                            : 'Truncated at max_tokens; raise max_tokens above'}
                        </span>
                      )}
                    </div>
                    {testParsedChat && (testParsedChat.content || testParsedChat.reasoning) && (
                      <div className="space-y-2 rounded-xl border border-hairline bg-surface p-3 text-xs leading-relaxed text-ink">
                        {testParsedChat.reasoning && (
                          <details className="rounded-lg border border-hairline bg-canvas px-2.5 py-1.5">
                            <summary className="cursor-pointer font-medium text-muted select-none">
                              {isZh ? '模型思考过程 (reasoning_content)' : 'Reasoning (reasoning_content)'}
                            </summary>
                            <div className="mt-1.5 whitespace-pre-wrap text-[11.5px] text-secondary max-h-40 overflow-auto">
                              {testParsedChat.reasoning}
                            </div>
                          </details>
                        )}
                        {testParsedChat.content ? (
                          <div className="whitespace-pre-wrap">{testParsedChat.content}</div>
                        ) : (
                          <div className="text-warn text-[11.5px]">
                            {isZh
                              ? '正文 content 为空：模型在思考阶段用完了 max_tokens，调大 max_tokens 或勾选「关闭思考」即可看到正文。'
                              : 'Empty content: reasoning consumed max_tokens. Increase max_tokens or disable thinking.'}
                          </div>
                        )}
                      </div>
                    )}
                    <pre
                      data-testid="playground-output"
                      className="max-h-64 overflow-auto rounded-xl border border-hairline bg-canvas p-3.5 font-mono text-xs leading-relaxed text-ink"
                    >
                      {testOutput}
                    </pre>
                  </div>
                ) : (
                  <div className="rounded-xl border border-dashed border-hairline bg-canvas px-4 py-6 text-center text-[13px] text-muted">
                    {isZh
                      ? '端点热态就绪后点击上方按钮发起真实调用；休眠态亦可直接发送请求触发按需拉起。'
                      : 'Send a live request once warm, or call directly to wake from sleeping.'}
                  </div>
                )}
              </Card>

              {/* Right: Copyable Integration Code */}
              <Card className="lg:col-span-6 p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline pb-3">
                  <div className="flex items-center gap-2">
                    <Code className="h-4 w-4 text-brand" weight="duotone" />
                    <h2 className="text-[15px] font-semibold text-ink">
                      {isZh ? '外部项目接入代码' : 'Integration Snippet'}
                    </h2>
                  </div>

                  <div className="inline-flex items-center gap-1 rounded-xl border border-hairline bg-canvas p-0.5">
                    {[
                      ...(ep.capability === 'llm'
                        ? [{ id: 'plugin' as const, label: isZh ? '翻译插件' : 'Plugin' }]
                        : []),
                      { id: 'python' as const, label: 'Python' },
                      { id: 'curl' as const, label: 'cURL' },
                      { id: 'ts' as const, label: 'TypeScript' },
                    ].map((lang) => (
                      <button
                        key={lang.id}
                        type="button"
                        data-testid={`ep-code-tab-${lang.id}`}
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

                <div className="grid grid-cols-1 gap-2">
                  <div className="flex items-center justify-between gap-2 rounded-xl border border-brand-border/50 bg-brand-soft/30 px-3 py-2">
                    <div className="min-w-0 flex items-center gap-2 font-mono text-xs text-ink">
                      <span className="font-semibold text-brand shrink-0">Base URL</span>
                      <span className="truncate">{`${origin}/api/v1/endpoints/${ep.id}`}</span>
                    </div>
                    <Button
                      variant="ghost"
                      size="sm"
                      data-testid="ep-copy-base-url-btn"
                      onClick={() => copyText(`${origin}/api/v1/endpoints/${ep.id}`, 'baseUrl')}
                    >
                      {copiedTarget === 'baseUrl' ? (
                        <Check className="h-3.5 w-3.5 text-ok" />
                      ) : (
                        <Copy className="h-3.5 w-3.5" />
                      )}
                      <span>
                        {copiedTarget === 'baseUrl'
                          ? isZh
                            ? '已复制'
                            : 'Copied'
                          : isZh
                            ? '复制 Base URL'
                            : 'Copy Base URL'}
                      </span>
                    </Button>
                  </div>

                  <div className="flex items-center justify-between gap-2 rounded-xl border border-hairline bg-canvas px-3 py-2">
                    <div className="min-w-0 flex items-center gap-2 font-mono text-xs text-ink">
                      <span className="font-semibold text-secondary shrink-0">Model</span>
                      <span className="truncate">{ep.model_name}</span>
                    </div>
                    <Button
                      variant="ghost"
                      size="sm"
                      data-testid="ep-copy-model-id-btn"
                      onClick={() => copyText(ep.model_name, 'model')}
                    >
                      {copiedTarget === 'model' ? (
                        <Check className="h-3.5 w-3.5 text-ok" />
                      ) : (
                        <Copy className="h-3.5 w-3.5" />
                      )}
                      <span>
                        {copiedTarget === 'model'
                          ? isZh
                            ? '已复制'
                            : 'Copied'
                          : isZh
                            ? '复制模型名'
                            : 'Copy Model'}
                      </span>
                    </Button>
                  </div>

                  <div className="flex items-center justify-between gap-2 rounded-xl border border-hairline bg-canvas px-3 py-2">
                    <div className="min-w-0 flex items-center gap-2 font-mono text-xs text-ink">
                      <span className="font-semibold text-brand shrink-0">POST</span>
                      <span className="truncate">
                        {`${origin}/api/v1/endpoints/${ep.id}/${protocolPath(ep.capability)}`}
                      </span>
                    </div>
                    <Button
                      variant="ghost"
                      size="sm"
                      onClick={() =>
                        copyText(
                          `${origin}/api/v1/endpoints/${ep.id}/${protocolPath(ep.capability)}`,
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
                          ? isZh
                            ? '已复制'
                            : 'Copied'
                          : isZh
                            ? '复制完整路径'
                            : 'Copy Full URL'}
                      </span>
                    </Button>
                  </div>
                </div>

                <div>
                  <pre className="max-h-72 overflow-auto rounded-xl border border-hairline bg-canvas p-4 font-mono text-xs leading-relaxed text-ink whitespace-pre">
                    {buildIntegrationCode(ep, codeLang, origin, locale)}
                  </pre>
                  <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs text-muted">
                      {isZh
                        ? '提示：可在左侧「接入集成」签发仅含 endpoints:invoke 作用域的受限密钥。'
                        : 'Tip: Mint a scoped endpoints:invoke key under Integrations.'}
                    </span>
                    <Button
                      variant="secondary"
                      size="sm"
                      onClick={() =>
                        copyText(buildIntegrationCode(ep, codeLang, origin, locale), 'code')
                      }
                    >
                      {copiedTarget === 'code' ? (
                        <Check className="h-3.5 w-3.5 text-ok" />
                      ) : (
                        <Copy className="h-3.5 w-3.5" />
                      )}
                      <span>
                        {copiedTarget === 'code'
                          ? isZh
                            ? '已复制代码'
                            : 'Copied'
                          : isZh
                            ? '复制代码'
                            : 'Copy Code'}
                      </span>
                    </Button>
                  </div>
                </div>
              </Card>
            </div>
            )}
          </div>
        );
      })()}

      {/* =====================================================================
          TAB 2: MY ENDPOINTS LEDGER
         ===================================================================== */}
      {activeTab === 'list' && (
        <div data-testid="ep-list-card" className="animate-panel">
          <Card className="overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline px-5 py-3.5">
              <div className="flex items-center gap-2.5 text-sm">
                <span className="font-semibold text-ink">
                  {isZh
                    ? `共 ${endpoints.length} 个模型端点`
                    : `${endpoints.length} Configured Endpoints`}
                </span>
                <span className="text-muted">·</span>
                <span className="text-[13px] text-ok font-medium">
                  {activeCount} {isZh ? '个活跃 / 抢卡中' : 'active / hunting'}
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
                {isZh ? '新建模型端点' : 'New Endpoint'}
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
                title={isZh ? '还没有模型 API 端点' : 'No Model Endpoints Yet'}
                description={
                  isZh
                    ? '在工作台输入任意 Hugging Face 模型 ID，完成多卡显存预检并编排抢卡阶梯；平时休眠 0 CU，需要时一键异步抢卡启动。'
                    : 'Configure any Hugging Face model in the workbench with multi-GPU preflight and hunting ladders. Sleeps at 0 CU when idle.'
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
                    {isZh ? '部署第一个模型端点' : 'Create First Endpoint'}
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
                    const effectiveCtx = getEffectiveMaxModelLen(ep);
                    const isCtxClamped =
                      effectiveCtx !== null &&
                      ep.max_model_len != null &&
                      effectiveCtx < ep.max_model_len;
                    const backingAcc = accounts.find((a) => a.id === ep.account_id) ?? null;
                    const isFrozen = backingAcc?.status === 'frozen';
                    const isAccountInactive = Boolean(backingAcc && backingAcc.status !== 'active');
                    const needsRecovery = ep.state === 'error' || ep.state === 'stopping' || isFrozen;
                    const ladderSummary =
                      ep.accelerator_fallback && ep.accelerator_fallback.length > 1
                        ? ep.accelerator_fallback.map((t) => t.accelerator).join('→')
                        : null;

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
                              {ep.adopted_external && (
                                <Badge tone="brand" mono={false}>
                                  {isZh ? '外部接管' : 'Adopted'}
                                </Badge>
                              )}
                              {ep.lifecycle_mode !== 'always_on' &&
                                (ep.pause_reason === 'anti_abuse_guard' ||
                                  ep.pause_reason === 'hunt_rate_limited') && (
                                  <Badge
                                    tone={
                                      ep.pause_reason === 'anti_abuse_guard' ? 'danger' : 'warn'
                                    }
                                    mono={false}
                                  >
                                    {formatEndpointPauseReason(ep.pause_reason, locale)}
                                  </Badge>
                                )}
                              {isCtxClamped && (
                                <Badge tone="brand">
                                  ctx {ep.max_model_len}→{effectiveCtx}
                                </Badge>
                              )}
                              {ep.schedule_config?.enabled && (
                                <Badge tone="neutral" mono={false}>
                                  <Clock className="h-3 w-3 inline mr-1" />
                                  {ep.schedule_config.time_hhmm}{' '}
                                  {ep.schedule_config.timezone === 'Asia/Tokyo' ? 'JST' : 'SGT'}
                                </Badge>
                              )}
                              {ep.lifecycle_mode === 'always_on' && (
                                <Badge tone={ep.keep_warm_active ? 'ok' : 'warn'} mono={false}>
                                  {ep.keep_warm_active
                                    ? (ep.rewake_attempts ?? 0) > 0 && ep.state !== 'warm'
                                      ? isZh
                                        ? `常驻自愈重试 (${ep.rewake_attempts ?? 0}/3)`
                                        : `Self-healing (${ep.rewake_attempts ?? 0}/3)`
                                      : isZh
                                        ? '24h 常驻'
                                        : 'Always-On'
                                    : formatEndpointPauseReason(ep.pause_reason, locale) ||
                                      (isZh ? '已暂停' : 'Paused')}
                                </Badge>
                              )}
                              {ep.health_failures > 0 && (
                                <Badge tone="danger" mono={false}>
                                  {isZh
                                    ? `失败 ${ep.health_failures} 次`
                                    : `${ep.health_failures} failures`}
                                </Badge>
                              )}
                              {needsRecovery && (
                                <Badge tone="danger" mono={false}>
                                  {isZh ? '需核查恢复' : 'Needs Recovery'}
                                </Badge>
                              )}
                            </div>

                            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-xs text-muted">
                              <span className="truncate max-w-[300px]">
                                {ep.model_name}
                                {ep.model_file ? ` / ${formatShortFileName(ep.model_file)}` : ''}
                              </span>
                              <span>
                                {ep.active_accelerator
                                  ? `${ep.active_accelerator}${ep.active_high_mem ? '(HM)' : ''}`
                                  : ladderSummary || ep.accelerator}
                                {' · '}
                                {ep.engine === 'llamacpp'
                                  ? `llamacpp${
                                      ep.engine_config &&
                                      typeof (ep.engine_config as LlamaCppEngineConfig)
                                        .kv_cache_type === 'string'
                                        ? ` · kv:${(ep.engine_config as LlamaCppEngineConfig).kv_cache_type}`
                                        : ''
                                    }`
                                  : ep.engine === 'comfyui'
                                    ? 'comfyui'
                                    : ep.quantization}
                                {effectiveCtx ? ` · ctx ${effectiveCtx}` : ''}
                              </span>
                              <span>{formatUnifiedSleepShort(ep, locale)}</span>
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

                            {ep.state === 'hunting' && ep.hunting_status_detail && (
                              <div className="flex items-center gap-1.5 text-xs text-warn font-mono">
                                <span className="truncate">
                                  {ep.hunting_status_detail}
                                  {ep.hunting_attempts ? ` (#${ep.hunting_attempts})` : ''}
                                </span>
                              </div>
                            )}
                            {ep.last_error && (
                              <div
                                data-testid={`ep-last-error-${ep.id}`}
                                className="flex items-center gap-1.5 text-xs text-danger"
                              >
                                <WarningCircle className="h-3.5 w-3.5 shrink-0" />
                                <span className="truncate">{ep.last_error}</span>
                              </div>
                            )}
                          </div>
                        </div>

                        <div className="flex flex-wrap items-center gap-2 shrink-0">
                          <Button
                            variant="secondary"
                            size="sm"
                            data-testid={`ep-logs-btn-${ep.id}`}
                            onClick={() => openRuntimeDrawer(ep, 'status')}
                          >
                            <SlidersHorizontal className="h-3.5 w-3.5 text-brand" />
                            {needsRecovery
                              ? isZh
                                ? '恢复 & 日志'
                                : 'Recover & Logs'
                              : isZh
                                ? '日志 & 管理'
                                : 'Logs & Ops'}
                          </Button>

                          <Button
                            variant="secondary"
                            size="sm"
                            onClick={() => openPlaygroundFor(ep)}
                          >
                            <TerminalWindow className="h-3.5 w-3.5 text-brand" />
                            {isZh ? '试跑 & 代码' : 'Test & Code'}
                          </Button>

                          {hasAdminScope && (
                            <Button
                              variant="secondary"
                              size="sm"
                              data-testid={`ep-edit-btn-${ep.id}`}
                              onClick={() => openRuntimeDrawer(ep, 'edit')}
                            >
                              <PencilSimple className="h-3.5 w-3.5" />
                              {isZh ? '编辑' : 'Edit'}
                            </Button>
                          )}

                          {hasAdminScope &&
                            (ep.state === 'sleeping' ||
                              ep.state === 'hunting' ||
                              (ep.state === 'error' && !ep.provider_runtime_id)) &&
                            (!backingAcc || backingAcc.provider === 'colab') &&
                            !isAccountInactive && (
                              <Button
                                variant="secondary"
                                size="sm"
                                data-testid={`ep-adopt-btn-${ep.id}`}
                                disabled={isEndpointBusy(ep.id)}
                                onClick={() => setAdoptTargetEp(ep)}
                              >
                                <Globe className="h-3.5 w-3.5 text-brand" />
                                {isZh ? '接管浏览器卡' : 'Adopt Browser GPU'}
                              </Button>
                            )}

                          {ep.state !== 'warm' &&
                          ep.state !== 'draining' &&
                          ep.state !== 'hunting' &&
                          ep.state !== 'warming' ? (
                            <Button
                              variant="primary"
                              size="sm"
                              data-testid={
                                ep.lifecycle_mode === 'always_on'
                                  ? `ep-resume-btn-${ep.id}`
                                  : `ep-wake-btn-${ep.id}`
                              }
                              disabled={
                                isEndpointBusy(ep.id) ||
                                ep.state === 'stopping' ||
                                ep.state === 'error' ||
                                isAccountInactive
                              }
                              onClick={() => void handleWake(ep, true)}
                            >
                              <Play className="h-3.5 w-3.5" weight="fill" />
                              {ep.hunting_config?.enabled
                                ? isZh
                                  ? '抢卡启动'
                                  : 'Hunt GPU'
                                : isZh
                                  ? '唤醒'
                                  : 'Wake'}
                            </Button>
                          ) : (
                            <Button
                              variant="secondary"
                              size="sm"
                              data-testid={
                                ep.state === 'hunting'
                                  ? `ep-cancel-hunt-btn-${ep.id}`
                                  : ep.lifecycle_mode === 'always_on'
                                    ? `ep-pause-btn-${ep.id}`
                                    : `ep-sleep-btn-${ep.id}`
                              }
                              disabled={
                                isEndpointBusy(ep.id) || !hasAdminScope || ep.state === 'draining'
                              }
                              onClick={() => void handleSleep(ep)}
                            >
                              <MoonStars className="h-3.5 w-3.5" />
                              {ep.state === 'hunting'
                                ? isZh
                                  ? '取消蹲卡 (0 CU)'
                                  : 'Cancel Hunt'
                                : ep.state === 'warming'
                                  ? isZh
                                    ? '取消启动'
                                    : 'Abort Wake'
                                  : ep.state === 'draining'
                                    ? isZh
                                      ? '排空中…'
                                      : 'Draining…'
                                    : ep.lifecycle_mode === 'always_on'
                                      ? isZh
                                        ? '暂停常驻'
                                        : 'Pause'
                                      : isZh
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
                                  {isZh ? '确认删除' : 'Confirm'}
                                </Button>
                                <Button
                                  variant="ghost"
                                  size="sm"
                                  disabled={isEndpointBusy(ep.id)}
                                  onClick={() => setConfirmDeleteId(null)}
                                >
                                  {isZh ? '取消' : 'Cancel'}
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
          VERIFIED PRESET PICKER MODAL
         ===================================================================== */}
      {modelModalOpen &&
        typeof document !== 'undefined' &&
        createPortal(
          <div
            className="fixed inset-0 z-50 flex items-center justify-center bg-ink/30 p-4 backdrop-blur-xs"
            role="dialog"
            aria-modal="true"
            aria-label={isZh ? '选择已验证模型模板' : 'Choose Verified Model Preset'}
            onMouseDown={(e) => {
              if (e.target === e.currentTarget) setModelModalOpen(false);
            }}
            data-testid="ep-model-picker-modal"
          >
            <div className="flex max-h-[84vh] w-full max-w-[740px] flex-col overflow-hidden rounded-2xl border border-hairline bg-surface shadow-popover animate-panel">
              <div className="flex items-center justify-between gap-3 border-b border-hairline px-5 py-4">
                <div>
                  <h2 className="text-base font-semibold text-ink">
                    {isZh
                      ? `已验证精选模型（${ALL_ENDPOINT_PRESETS.length} 款开箱即用）`
                      : `Verified Preset Models (${ALL_ENDPOINT_PRESETS.length} Ready)`}
                  </h2>
                  <p className="text-xs text-muted mt-0.5">
                    {isZh
                      ? '均已通过显存与配置核验；也可以关闭弹窗直接在工作台输入任意公开 Hugging Face 模型 ID 或 URL'
                      : 'Verified presets ready to deploy, or enter any public Hugging Face ID/URL directly in the workbench'}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setModelModalOpen(false)}
                  aria-label={isZh ? '关闭弹窗' : 'Close dialog'}
                  className="flex h-8 w-8 items-center justify-center rounded-lg text-muted hover:bg-subtle hover:text-ink transition-colors cursor-pointer"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>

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
                      isZh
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

                <div className="flex flex-wrap items-center gap-1">
                  {(
                    [
                      { id: 'all', zh: '全部', en: 'All' },
                      { id: 'llm', zh: '对话与翻译', en: 'LLM / Chat' },
                      { id: 'embedding', zh: '语义向量', en: 'Embedding' },
                      { id: 'rerank', zh: '搜索精排', en: 'Rerank' },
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
                        <span>{isZh ? tab.zh : tab.en}</span>
                        <span className="font-mono text-xs opacity-75 tabular">
                          {presetCapCounts[tab.id]}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="flex-1 overflow-y-auto divide-y divide-hairline">
                {filteredPresets.length === 0 ? (
                  <div className="px-6 py-10 text-center space-y-2">
                    <p className="text-sm text-muted">
                      {isZh
                        ? '没有匹配的内置模板，可在工作台直接填写任意 Hugging Face 模型 ID。'
                        : 'No matching preset. Enter any Hugging Face model ID directly in the workbench.'}
                    </p>
                  </div>
                ) : (
                  modalPagination.pageItems.map((p) => (
                    <button
                      key={p.id}
                      type="button"
                      data-modal-model={p.id}
                      onClick={() => {
                        setSelectedPreset(p);
                        setModelModalOpen(false);
                      }}
                      className="w-full px-5 py-3.5 flex items-center justify-between gap-4 text-left hover:bg-canvas transition-colors cursor-pointer"
                    >
                      <div className="flex items-center gap-3 min-w-0">
                        <ModelBrandLogo
                          logoKey={resolveLogoKeyForModelId(p.model_name)}
                          size="sm"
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
                          </div>
                          <p className="mt-0.5 text-[13px] text-muted truncate">
                            {isZh ? p.descZh : p.descEn}
                          </p>
                        </div>
                      </div>
                      <div className="text-right font-mono text-xs text-secondary tabular whitespace-nowrap shrink-0">
                        <div className="font-semibold text-ink">
                          {p.accelerator} · {p.quantization}
                        </div>
                        <div className="text-muted">
                          {p.paramsLabel} · {formatEst15MinCu(p.accelerator)}
                        </div>
                      </div>
                    </button>
                  ))
                )}
              </div>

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

      {/* =====================================================================
          UNIFIED RUNTIME OPERATIONS & CONFIGURATION DRAWER
         ===================================================================== */}
      <EndpointRuntimeDrawer
        open={Boolean(activeDrawerEp)}
        endpoint={activeDrawerEp}
        initialSection={drawerInitialSection}
        onClose={() => setDrawerEpId(null)}
        client={client}
        locale={locale}
        hasAdminScope={hasAdminScope}
        isAdmin={effectiveIsAdmin}
        accounts={accounts}
        providers={providers}
        onNotify={onNotify}
        onRefresh={onRefresh}
        onEndpointUpdated={(updated) => {
          if (lastCreatedEp?.id === updated.id) {
            setLastCreatedEp(updated);
          }
        }}
      />

      {adoptTargetEp && (
        <AdoptColabSessionModal
          open={Boolean(adoptTargetEp)}
          onClose={() => setAdoptTargetEp(null)}
          client={client}
          locale={locale}
          accountId={adoptTargetEp.account_id}
          endpointId={adoptTargetEp.id}
          targetLabel={`${adoptTargetEp.id} (${adoptTargetEp.model_name})`}
          onAdopt={async (remoteEndpointId) => {
            const target = adoptTargetEp;
            const updated = await client.adoptEndpoint(target.id, remoteEndpointId, {
              wait: false,
            });
            if (lastCreatedEp?.id === target.id) {
              setLastCreatedEp(updated);
            }
            onNotify(
              'ok',
              isZh
                ? `已接管浏览器 Colab 会话 ${remoteEndpointId}，正在后台启动模型引擎（0 assign）`
                : `Adopted browser Colab session ${remoteEndpointId}; bootstrapping worker (0 assign).`
            );
            setAdoptTargetEp(null);
            await onRefresh();
            openRuntimeDrawer(updated, 'status');
          }}
        />
      )}
    </div>
  );
};

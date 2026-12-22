import {
  ArrowsClockwise,
  CaretDown,
  CaretRight,
  CheckCircle,
  CircleNotch,
  Cpu,
  Keyboard,
  List,
  ListBullets,
  MagnifyingGlass,
  Moon,
  ShieldCheck,
  SignOut,
  Sun,
  WarningCircle,
  X,
} from '@phosphor-icons/react';
import { useIsFetching, useQuery, useQueryClient } from '@tanstack/react-query';
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { A2UISurface } from './components/A2UISurface';
import { AccountsView } from './components/AccountsView';
import { AuthScreen } from './components/AuthScreen';
import { BrandMark, BrandWordmark } from './components/BrandMark';
import { EndpointsView } from './components/EndpointsView';
import { ImageStudioView } from './components/ImageStudioView';
import { IntegrationsView } from './components/IntegrationsView';
import { JobInspectorDrawer } from './components/JobInspectorDrawer';
import {
  DEFAULT_QUICKSTART_DRAFT,
  type EndpointPrefill,
  formatEst15MinCu,
  GPU_CU_PER_HOUR,
  type QuickStartDraft,
  QuickStartView,
  RECIPES,
} from './components/QuickStartView';
import { TeamSecurityView } from './components/TeamSecurityView';
import {
  Pagination,
  TABLE_PAGE_SIZES,
  useClientPagination,
} from './components/ui/Pagination';
import {
  Badge,
  Button,
  Card,
  EmptyState,
  ErrorNotice,
  ResourceStrip,
  statusToTone,
} from './components/ui/primitives';
import {
  type A2UIActionEvent,
  A2UIMessageProcessor,
  type A2UISurfaceState,
} from './lib/a2ui';
import {
  ApiClient,
  ApiError,
  type AuthMeResponse,
  type AuthStatusResponse,
  type JobRecord,
  type TemplateInfo,
  type UserRecord,
} from './lib/api';
import { formatAccountBalance, summarizeBalancesByUnit } from './lib/billing';
import {
  copy,
  formatCleanupState,
  formatJobStatus,
  formatRuntimeState,
  type Locale,
} from './lib/i18n';
import { useFocusTrap } from './lib/useFocusTrap';

type NavKey =
  | 'quickstart'
  | 'studio'
  | 'overview'
  | 'endpoints'
  | 'jobs'
  | 'runtimes'
  | 'accounts'
  | 'integrations'
  | 'security';

function buildOverviewA2UISurface(
  templates: TemplateInfo[],
  jobs: JobRecord[],
  accountsCount: number,
  locale: Locale,
  dataOverrides: Record<string, unknown>
): A2UISurfaceState {
  const proc = new A2UIMessageProcessor();
  const failedJob = jobs.find(
    (j) => j.status === 'failed' || j.status === 'interrupted'
  );
  const zeroInputTemplates = templates.filter((t) => t.expected_inputs.length === 0);
  const dispatchableTemplates =
    zeroInputTemplates.length > 0 ? zeroInputTemplates : templates;
  const defaultTemplate =
    dispatchableTemplates.find((t) => t.name === 'gpu-smoke-test')?.name ??
    dispatchableTemplates[0]?.name ??
    'gpu-smoke-test';
  const activeTplName = String(dataOverrides.templateName ?? defaultTemplate);
  const activeTplObj = dispatchableTemplates.find((t) => t.name === activeTplName);
  const accOptions =
    activeTplObj && Object.keys(activeTplObj.estimated_cu_per_hour).length > 0
      ? Object.keys(activeTplObj.estimated_cu_per_hour)
      : ['CPU', 'T4', 'L4', 'G4', 'A100'];

  if (failedJob) {
    proc.processMessage({
      type: 'createSurface',
      surfaceId: 'overview_agent_surface',
      rootId: 'root',
      catalogVersion: 'gpu-boats/v1',
      dataModel: {
        jobId: failedJob.id.slice(0, 8),
        errCode: failedJob.error_code ?? 'UNKNOWN_ERROR',
        errMsg: failedJob.error_message ?? 'Inspect logs before retrying.',
        cleanup: failedJob.runtime_cleanup_state,
        ...dataOverrides,
      },
      components: [
        {
          id: 'root',
          type: 'Column',
          props: { gap: 'md' },
          children: ['hdr', 'banner', 'kv', 'act'],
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
            level: 2,
            text: locale === 'zh' ? '异常诊断与核查' : 'Diagnostic Surface',
          },
        },
        {
          id: 'badge',
          type: 'Badge',
          props: { label: 'A2UI v1.0', tone: 'brand' },
        },
        {
          id: 'banner',
          type: 'Banner',
          props: {
            tone: 'danger',
            title: '$.errCode',
            body: '$.errMsg',
          },
        },
        {
          id: 'kv',
          type: 'KeyValueTable',
          props: {
            rows: [
              { key: 'Job', value: '$.jobId' },
              { key: 'Cleanup State', value: '$.cleanup' },
            ],
          },
        },
        {
          id: 'act',
          type: 'ActionButton',
          props: {
            actionId: 'inspect_job',
            label: locale === 'zh' ? '打开日志抽屉核查' : 'Inspect Job Logs',
            variant: 'secondary',
            payload: { jobId: failedJob.id },
          },
        },
      ],
    });
  } else {
    proc.processMessage({
      type: 'createSurface',
      surfaceId: 'overview_agent_surface',
      rootId: 'root',
      catalogVersion: 'gpu-boats/v1',
      dataModel: {
        templateName: defaultTemplate,
        accelerator: 'CPU',
        maxCu: 1.0,
        accountsCount: String(accountsCount),
        templatesCount: String(templates.length),
        ...dataOverrides,
      },
      components: [
        {
          id: 'root',
          type: 'Column',
          props: { gap: 'md' },
          children: ['hdr', 'desc', 'strip', 'div', 'f_tpl', 'f_acc', 'f_cu', 'launch'],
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
            level: 2,
            text: locale === 'zh' ? 'A2UI 快速算力调度' : 'A2UI Quick Dispatch',
          },
        },
        {
          id: 'badge',
          type: 'Badge',
          props: { label: 'Trusted Catalog', tone: 'brand' },
        },
        {
          id: 'desc',
          type: 'Text',
          props: {
            tone: 'muted',
            text:
              locale === 'zh'
                ? '由受信任 A2UI Catalog 声明式渲染。所有消耗 CU 的操作均需人类二次确认。'
                : 'Rendered declaratively via Trusted Catalog. All CU-spending actions require explicit human confirmation.',
          },
        },
        {
          id: 'strip',
          type: 'MetricStrip',
          props: {
            items: [
              {
                label: locale === 'zh' ? '已加载模板' : 'Templates',
                value: '$.templatesCount',
              },
              {
                label: locale === 'zh' ? '受管账号' : 'Accounts',
                value: '$.accountsCount',
              },
            ],
          },
        },
        { id: 'div', type: 'Divider' },
        {
          id: 'f_tpl',
          type: 'FormField',
          props: {
            bind: 'templateName',
            label: locale === 'zh' ? '目标模板' : 'Template',
            fieldType: 'select',
            options:
              dispatchableTemplates.length > 0
                ? dispatchableTemplates.map((t) => t.name)
                : ['gpu-smoke-test'],
          },
        },
        {
          id: 'f_acc',
          type: 'FormField',
          props: {
            bind: 'accelerator',
            label: locale === 'zh' ? '计算加速器' : 'Accelerator',
            fieldType: 'select',
            options: accOptions,
          },
        },
        {
          id: 'f_cu',
          type: 'FormField',
          props: {
            bind: 'maxCu',
            label: locale === 'zh' ? 'CU 预算上限' : 'CU Budget Cap',
            fieldType: 'number',
          },
        },
        {
          id: 'launch',
          type: 'ActionButton',
          props: {
            actionId: 'quick_dispatch',
            label: locale === 'zh' ? '提交受控任务' : 'Dispatch Controlled Job',
            confirmLabel:
              locale === 'zh'
                ? '确认按此预算申请远端 Runtime？'
                : 'Confirm provisioning remote Runtime under this budget?',
            requiresConfirmation: true,
            variant: 'primary',
          },
        },
      ],
    });
  }

  return proc.getSurface('overview_agent_surface')!;
}

export const App: React.FC = () => {
  const qc = useQueryClient();
  const isFetchingAny = useIsFetching() > 0;
  const [nav, setNav] = useState<NavKey>('quickstart');
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [anchorPopoverOpen, setAnchorPopoverOpen] = useState(false);
  const [userMenuOpen, setUserMenuOpen] = useState(false);
  const userMenuRef = useRef<HTMLDivElement | null>(null);
  const [locale, setLocale] = useState<Locale>(() =>
    localStorage.getItem('gpu_boats_locale') === 'en' ? 'en' : 'zh'
  );
  const [dark, setDark] = useState<boolean>(() =>
    localStorage.getItem('gpu_boats_theme') === 'dark'
  );
  const [draftRestored, setDraftRestored] = useState<boolean>(false);
  const [qsDraft, setQsDraft] = useState<QuickStartDraft>(DEFAULT_QUICKSTART_DRAFT);
  const [opError, setOpError] = useState<{ title: string; detail: string } | null>(null);
  const [authPhase, setAuthPhase] = useState<'loading' | 'unauthenticated' | 'authenticated' | 'boot_error'>('loading');
  const [authStatus, setAuthStatus] = useState<AuthStatusResponse | null>(null);
  const [authUser, setAuthUser] = useState<UserRecord | null>(null);
  const [authScopes, setAuthScopes] = useState<string[]>([]);
  const [bootError, setBootError] = useState<string | null>(null);
  const [networkError, setNetworkError] = useState<string | null>(null);
  const [toast, setToast] = useState<{ tone: 'ok' | 'danger'; msg: string } | null>(null);
  const toastTimerRef = useRef<number | null>(null);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [overviewData, setOverviewData] = useState<Record<string, unknown>>({});
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [jobSearch, setJobSearch] = useState('');
  const [debouncedJobSearch, setDebouncedJobSearch] = useState('');
  const [jobStatusFilter, setJobStatusFilter] = useState<string>('all');
  const [jobAccountFilter, setJobAccountFilter] = useState<string>('all');
  const [jobTemplateFilter, setJobTemplateFilter] = useState<string>('all');
  const [jobPage, setJobPage] = useState(1);
  const [jobPageSize, setJobPageSize] = useState<number>(TABLE_PAGE_SIZES[0]);
  const [endpointPrefill, setEndpointPrefill] = useState<EndpointPrefill | null>(null);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const jobSearchRef = useRef<HTMLInputElement | null>(null);
  const shortcutsRef = useRef<HTMLDivElement | null>(null);
  useFocusTrap(shortcutsRef, shortcutsOpen);

  useEffect(() => {
    const trimmed = jobSearch.trim();
    if (!trimmed) {
      setDebouncedJobSearch('');
      return;
    }
    const timer = window.setTimeout(() => setDebouncedJobSearch(trimmed), 200);
    return () => window.clearTimeout(timer);
  }, [jobSearch]);

  useEffect(() => {
    setJobPage(1);
  }, [debouncedJobSearch, jobStatusFilter, jobAccountFilter, jobTemplateFilter, jobPageSize]);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark);
    localStorage.setItem('gpu_boats_theme', dark ? 'dark' : 'light');
  }, [dark]);

  useEffect(() => {
    localStorage.setItem('gpu_boats_locale', locale);
    document.documentElement.lang = locale === 'zh' ? 'zh-CN' : 'en';
  }, [locale]);

  const draftStorageKey = useCallback(
    (uid: string) => `gpu_boats_qs_draft_v2:${uid}`,
    []
  );

  const loadUserDraft = useCallback(
    (uid: string) => {
      try {
        const raw = sessionStorage.getItem(draftStorageKey(uid));
        if (raw) {
          const parsed = JSON.parse(raw) as Partial<QuickStartDraft>;
          setQsDraft({
            ...DEFAULT_QUICKSTART_DRAFT,
            ...parsed,
            step: parsed.step === 2 ? 2 : 1,
          });
          setDraftRestored(true);
          return;
        }
      } catch {
        // ignore corrupted sessionStorage
      }
      setQsDraft(DEFAULT_QUICKSTART_DRAFT);
      setDraftRestored(false);
    },
    [draftStorageKey]
  );

  const updateQsDraft = (patch: Partial<QuickStartDraft>) => {
    setDraftRestored(false);
    setQsDraft((prev) => {
      const next = { ...prev, ...patch };
      if (authUser?.id) {
        try {
          sessionStorage.setItem(draftStorageKey(authUser.id), JSON.stringify(next));
        } catch {
          // ignore storage quota
        }
      }
      return next;
    });
  };

  const resetQsDraft = useCallback(
    (clearPersistedForUserId?: string) => {
      setDraftRestored(false);
      setQsDraft(DEFAULT_QUICKSTART_DRAFT);
      try {
        sessionStorage.removeItem('gpu_boats_qs_draft_v1');
        sessionStorage.removeItem('colab_casa_qs_draft_v1');
        const targetUid = clearPersistedForUserId ?? authUser?.id;
        if (targetUid) {
          sessionStorage.removeItem(draftStorageKey(targetUid));
        }
      } catch {
        // ignore
      }
    },
    [authUser?.id, draftStorageKey]
  );

  const t = copy[locale];
  const client = useMemo(() => new ApiClient(), []);
  const sessionKey = authUser?.id ?? '';
  const hasAdminScope = authScopes.includes('admin');
  const canManageEndpoints = hasAdminScope || authScopes.includes('endpoints:manage');
  const canWriteJobs = hasAdminScope || authScopes.includes('jobs:write');
  // Members can stop their OWN job-associated runtimes (backend enforces ownership — P2-06)
  const canStopVisibleRuntime = canWriteJobs || authScopes.includes('templates:run');
  const a2uiDispatchRef = useRef<{ sig: string; key: string } | null>(null);
  const enabled = authPhase === 'authenticated' && Boolean(authUser);

  // Proactively wipe any legacy browser API key and un-namespaced draft left from older builds
  useEffect(() => {
    try {
      localStorage.removeItem('gpu_boats_api_key');
      localStorage.removeItem('colab_casa_api_key');
      sessionStorage.removeItem('gpu_boats_qs_draft_v1');
      sessionStorage.removeItem('colab_casa_qs_draft_v1');
    } catch {
      // ignore
    }
  }, []);

  const bootstrapAuth = useCallback(async () => {
    setAuthPhase('loading');
    setBootError(null);
    setNetworkError(null);
    try {
      const st = await client.getAuthStatus();
      setAuthStatus(st);
      if (st.authenticated && !st.needs_setup) {
        const meResult = await client.getMe().catch((err) => {
          if (err instanceof ApiError && err.status === 401) {
            return null;
          }
          throw err;
        });
        if (meResult) {
          client.setCsrfToken(meResult.csrf_token);
          setAuthUser(meResult.user);
          setAuthScopes(meResult.scopes);
          loadUserDraft(meResult.user.id);
          setAuthPhase('authenticated');
          return;
        }
      }
      client.clearCsrfToken();
      setAuthUser(null);
      setAuthScopes([]);
      setAuthPhase('unauthenticated');
    } catch (err) {
      client.clearCsrfToken();
      setAuthUser(null);
      setAuthScopes([]);
      setBootError(err instanceof Error ? err.message : String(err));
      setAuthPhase('boot_error');
    }
  }, [client, loadUserDraft]);

  useEffect(() => {
    void bootstrapAuth();
  }, [bootstrapAuth]);

  // Close top-bar user dropdown on outside click
  useEffect(() => {
    if (!userMenuOpen) return;
    const onDown = (e: MouseEvent) => {
      if (userMenuRef.current && !userMenuRef.current.contains(e.target as Node)) {
        setUserMenuOpen(false);
      }
    };
    window.addEventListener('mousedown', onDown);
    return () => window.removeEventListener('mousedown', onDown);
  }, [userMenuOpen]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (userMenuOpen) {
          setUserMenuOpen(false);
          return;
        }
        if (shortcutsOpen) {
          setShortcutsOpen(false);
          return;
        }
        if (selectedJobId) {
          setSelectedJobId(null);
          return;
        }
      }
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName;
      if (
        tag === 'INPUT' ||
        tag === 'TEXTAREA' ||
        tag === 'SELECT' ||
        target?.isContentEditable
      ) {
        return;
      }
      if (e.key === '?' && enabled) {
        e.preventDefault();
        setShortcutsOpen((v) => !v);
      } else if (e.key === '/' && enabled) {
        e.preventDefault();
        setNav('jobs');
        window.requestAnimationFrame(() => jobSearchRef.current?.focus());
      } else if (e.key === 'r' && enabled && !selectedJobId && !shortcutsOpen) {
        e.preventDefault();
        void qc.invalidateQueries();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [selectedJobId, shortcutsOpen, enabled, userMenuOpen, qc]);

  const presetsQ = useQuery({
    queryKey: ['model-presets', sessionKey],
    queryFn: () => client.listModelPresets(),
    enabled,
  });
  const providersQ = useQuery({
    queryKey: ['providers', sessionKey],
    queryFn: () => client.listProviders(),
    enabled,
  });
  const accountsQ = useQuery({
    queryKey: ['accounts', sessionKey],
    queryFn: () => client.listAccounts(),
    enabled,
  });
  const templatesQ = useQuery({
    queryKey: ['templates', sessionKey],
    queryFn: () => client.listTemplates(),
    enabled,
  });
  const jobsQ = useQuery({
    queryKey: ['jobs', sessionKey],
    queryFn: () => client.listJobsPage({ limit: 50, offset: 0 }),
    enabled,
    refetchInterval: 4000,
    refetchIntervalInBackground: false,
  });
  const jobsPageQ = useQuery({
    queryKey: [
      'jobs-page',
      sessionKey,
      jobPage,
      jobPageSize,
      jobStatusFilter,
      jobAccountFilter,
      jobTemplateFilter,
      debouncedJobSearch,
    ],
    queryFn: () =>
      client.listJobsPage({
        limit: jobPageSize,
        offset: (jobPage - 1) * jobPageSize,
        status: jobStatusFilter,
        accountId: jobAccountFilter,
        templateName: jobTemplateFilter,
        q: debouncedJobSearch,
      }),
    enabled: enabled && nav === 'jobs',
    placeholderData: (prev) => prev,
    refetchInterval: 4000,
    refetchIntervalInBackground: false,
  });
  const runtimesQ = useQuery({
    queryKey: ['runtimes', sessionKey],
    queryFn: () => client.listRuntimes(),
    enabled,
    refetchInterval: 4000,
    refetchIntervalInBackground: false,
  });
  const endpointsQ = useQuery({
    queryKey: ['endpoints', sessionKey],
    queryFn: () => client.listEndpoints(),
    enabled,
    refetchInterval: (query) => {
      const list = query.state.data ?? [];
      return list.some(
        (e) =>
          e.state === 'hunting' ||
          e.state === 'warming' ||
          e.state === 'draining' ||
          e.state === 'stopping'
      )
        ? 3000
        : 5000;
    },
    refetchIntervalInBackground: false,
  });

  const presets = presetsQ.data ?? [];
  const providers = providersQ.data ?? [];
  const accounts = accountsQ.data ?? [];
  const templates = templatesQ.data ?? [];
  const jobs = jobsQ.data?.items ?? [];
  const totalJobsCount = jobsQ.data?.total ?? jobs.length;
  const pagedJobs = jobsPageQ.data?.items ?? [];
  const jobsPageTotal = jobsPageQ.data?.total ?? pagedJobs.length;
  const runtimes = runtimesQ.data ?? [];
  const endpoints = endpointsQ.data ?? [];

  useEffect(() => {
    const maxPages = Math.max(1, Math.ceil(jobsPageTotal / jobPageSize));
    if (jobPage > maxPages) {
      setJobPage(maxPages);
    }
  }, [jobsPageTotal, jobPageSize, jobPage]);

  const selectedJob = useMemo(
    () =>
      pagedJobs.find((j) => j.id === selectedJobId) ??
      jobs.find((j) => j.id === selectedJobId) ??
      null,
    [pagedJobs, jobs, selectedJobId]
  );

  const overviewJobsPagination = useClientPagination(jobs, 10, TABLE_PAGE_SIZES);
  const runtimesPagination = useClientPagination(runtimes, 10, TABLE_PAGE_SIZES);

  const handleReuseJobTemplate = (job: JobRecord) => {
    const rec = RECIPES.find((r) => r.template === job.template_name);
    if (!rec) return;
    const acc = String(job.payload.accelerator ?? 'T4');
    const mins = Math.max(2, Math.min(120, Math.round(job.timeout_seconds / 60)));
    updateQsDraft({
      step: 1,
      template: rec.template,
      modelId: rec.defaultModel,
      quant: rec.defaultQuant,
      accountId: job.account_id,
      accelerator: acc,
      acceleratorTouched: true,
      maxCu: Math.max(0.5, Math.min(25, job.max_cu_budget)),
      minutes: mins,
      reuseNotice:
        locale === 'zh'
          ? `已从任务 ${job.id.slice(0, 8)} 复用模板（${rec.template}）、账号、卡型与预算；具体模板参数已重置为默认值，请核对后重新体检并确认。`
          : `Duplicated template (${rec.template}), account, GPU, and budget from job ${job.id.slice(0, 8)}; template parameters were reset to defaults—please verify before launching.`,
    });
    setSelectedJobId(null);
    setNav('quickstart');
  };

  const clearEphemeralNotices = useCallback(() => {
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
      toastTimerRef.current = null;
    }
    setToast(null);
    setOpError(null);
  }, []);

  const handleSessionExpired = useCallback(async () => {
    const prevUid = authUser?.id;
    client.clearCsrfToken();
    qc.clear();
    clearEphemeralNotices();
    resetQsDraft(prevUid);
    setEndpointPrefill(null);
    setOverviewData({});
    setJobSearch('');
    setDebouncedJobSearch('');
    setJobStatusFilter('all');
    setJobAccountFilter('all');
    setJobTemplateFilter('all');
    setAuthUser(null);
    setAuthScopes([]);
    setSelectedJobId(null);
    setUserMenuOpen(false);
    setNav('quickstart');
    try {
      const st = await client.getAuthStatus();
      setAuthStatus(st);
    } catch {
      // keep previous status
    }
    setAuthPhase('unauthenticated');
  }, [authUser?.id, client, qc, clearEphemeralNotices, resetQsDraft]);

  // Runtime 401 -> immediately clear cache & return to login screen; network/5xx -> warning
  useEffect(() => {
    if (!enabled) return;
    const errs = [
      providersQ.error,
      accountsQ.error,
      jobsQ.error,
      jobsPageQ.error,
      runtimesQ.error,
      templatesQ.error,
      presetsQ.error,
      endpointsQ.error,
    ].filter(Boolean);
    for (const err of errs) {
      if (err instanceof ApiError) {
        if (err.status === 401) {
          void handleSessionExpired();
          return;
        }
        if (err.isNetworkError || err.status >= 500 || err.status >= 400) {
          setNetworkError(err.message);
          return;
        }
      }
    }
    setNetworkError(null);
  }, [
    enabled,
    providersQ.error,
    accountsQ.error,
    jobsQ.error,
    jobsPageQ.error,
    runtimesQ.error,
    templatesQ.error,
    presetsQ.error,
    endpointsQ.error,
    handleSessionExpired,
  ]);

  const coreLoading =
    enabled &&
    (accountsQ.isLoading || providersQ.isLoading || jobsQ.isLoading || runtimesQ.isLoading);

  const notify = (tone: 'ok' | 'danger', msg: string) => {
    if (tone === 'danger') {
      setOpError({
        title: locale === 'zh' ? '操作未完成' : 'Action Failed',
        detail: msg,
      });
      return;
    }
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
    }
    setToast({ tone, msg });
    toastTimerRef.current = window.setTimeout(() => {
      setToast(null);
      toastTimerRef.current = null;
    }, 4500);
  };

  const refreshAll = async () => {
    setNetworkError(null);
    await qc.invalidateQueries();
  };

  const handleAuthenticated = (me: AuthMeResponse) => {
    // Clear any prior user's query cache, transient notices, and in-memory drafts (P2-1 & P2-6)
    qc.clear();
    clearEphemeralNotices();
    setEndpointPrefill(null);
    setOverviewData({});
    setJobSearch('');
    setDebouncedJobSearch('');
    setJobStatusFilter('all');
    setJobAccountFilter('all');
    setJobTemplateFilter('all');
    client.setCsrfToken(me.csrf_token);
    setAuthUser(me.user);
    setAuthScopes(me.scopes);
    loadUserDraft(me.user.id);
    setAuthStatus((prev) =>
      prev
        ? { ...prev, needs_setup: false, authenticated: true, setup_requires_token: false }
        : prev
    );
    setSelectedJobId(null);
    setNetworkError(null);
    setNav('quickstart');
    setAuthPhase('authenticated');
  };

  const handlePasswordRotated = (me: AuthMeResponse) => {
    client.setCsrfToken(me.csrf_token);
    setAuthUser(me.user);
    setAuthScopes(me.scopes);
  };

  const handleLogout = async () => {
    setUserMenuOpen(false);
    try {
      await client.logout();
      await handleSessionExpired();
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        await handleSessionExpired();
        return;
      }
      notify(
        'danger',
        locale === 'zh'
          ? '退出登录请求失败，服务端会话可能仍然有效；请检查网络后重试。'
          : 'Sign-out request failed and your server session may still be active. Please retry.'
      );
    }
  };

  const handleLogoutAll = async () => {
    setUserMenuOpen(false);
    try {
      await client.logoutAll();
      await handleSessionExpired();
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        await handleSessionExpired();
        return;
      }
      notify(
        'danger',
        locale === 'zh'
          ? '全部设备下线请求失败，其他设备会话可能尚未吊销；请检查网络后重试。'
          : 'Failed to revoke all device sessions on server. Please check your connection and retry.'
      );
    }
  };

  const handleA2UIAction = async (ev: A2UIActionEvent) => {
    setBusyAction(ev.actionId);
    try {
      if (ev.actionId === 'inspect_job') {
        setSelectedJobId(String(ev.payload.jobId));
        setNav('jobs');
        return;
      }
      const primaryAcc = accounts[0]?.id;
      if (!primaryAcc) {
        notify(
          'danger',
          locale === 'zh' ? '请先在「算力平台」页接入算力账号' : 'Connect a compute platform first'
        );
        return;
      }
      if (ev.actionId === 'quick_dispatch') {
        const tplName = String(ev.dataModel.templateName ?? 'gpu-smoke-test');
        const matchedTpl = templates.find((t) => t.name === tplName);
        const schemaProps = matchedTpl?.parameters_schema.properties ?? {};
        const params: Record<string, unknown> = {};
        if (Object.hasOwn(schemaProps, 'model_name')) {
          params.model_name = 'google/embeddinggemma-2';
        }
        const chosenAcc = String(ev.dataModel.accelerator ?? 'CPU');
        const validAcc =
          matchedTpl && Object.keys(matchedTpl.estimated_cu_per_hour).length > 0
            ? Object.hasOwn(matchedTpl.estimated_cu_per_hour, chosenAcc)
              ? chosenAcc
              : (matchedTpl.recommended_accelerators[0] ?? Object.keys(matchedTpl.estimated_cu_per_hour)[0])
            : chosenAcc;
        const rawMaxCu = Number(ev.dataModel.maxCu);
        const safeMaxCu = Number.isFinite(rawMaxCu) && rawMaxCu > 0 ? rawMaxCu : 1.0;
        const dispatchSig = JSON.stringify([primaryAcc, tplName, validAcc, safeMaxCu, params]);
        if (a2uiDispatchRef.current?.sig !== dispatchSig) {
          a2uiDispatchRef.current = {
            sig: dispatchSig,
            key: `ui-${crypto.randomUUID().slice(0, 12)}`,
          };
        }
        const created = await client.runTemplate(tplName, {
          account_id: primaryAcc,
          idempotency_key: a2uiDispatchRef.current.key,
          accelerator: validAcc,
          params,
          timeout_seconds: 180,
          max_cu_budget: safeMaxCu,
        });
        a2uiDispatchRef.current = null;
        notify('ok', `Job ${created.id.slice(0, 8)} queued`);
        setSelectedJobId(created.id);
        await refreshAll();
      }
    } catch (err) {
      notify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  };

  const overviewSurface = useMemo(
    () => buildOverviewA2UISurface(templates, jobs, accounts.length, locale, overviewData),
    [templates, jobs, accounts.length, locale, overviewData]
  );

  // Flat top-level navigation (member sees Security; admin sees Integrations + Team & Security)
  const navItems: Array<{ key: NavKey; label: string; count?: number }> = [
    { key: 'quickstart', label: t.nav.quickstart },
    {
      key: 'studio',
      label: t.nav.studio,
      count: enabled ? endpoints.filter((e) => e.capability === 'image').length || undefined : undefined,
    },
    {
      key: 'endpoints',
      label: t.nav.endpoints,
      count: enabled ? endpoints.length : undefined,
    },
    {
      key: 'jobs',
      label: t.nav.jobs,
      count: enabled ? totalJobsCount : undefined,
    },
    {
      key: 'accounts',
      label: locale === 'zh' ? '算力平台' : 'Platforms',
      count: enabled ? accounts.length : undefined,
    },
    {
      key: 'runtimes',
      label: t.nav.runtimes,
      count: enabled
        ? runtimes.filter((r) => r.state === 'active' || r.state === 'creating').length
        : undefined,
    },
    ...(hasAdminScope ? [{ key: 'integrations' as NavKey, label: t.nav.integrations }] : []),
    { key: 'overview', label: t.nav.overview },
    {
      key: 'security',
      label: hasAdminScope
        ? t.nav.security
        : locale === 'zh'
          ? '账户安全'
          : 'Security',
    },
  ];

  const groupedBalances = useMemo(
    () => summarizeBalancesByUnit(accounts, providers, locale, 0),
    [accounts, providers, locale]
  );
  const activeRuntimeCount = runtimes.filter(
    (r) => r.state === 'active' || r.state === 'creating'
  ).length;
  const mergedJobsById = new Map(jobs.map((j) => [j.id, j]));
  for (const pj of pagedJobs) {
    mergedJobsById.set(pj.id, pj);
  }
  const activeJobCount = Array.from(mergedJobsById.values()).filter((j) =>
    ['queued', 'provisioning', 'uploading', 'running', 'downloading'].includes(j.status)
  ).length;
  const activeWorkloadCount = Math.max(activeRuntimeCount, activeJobCount);

  const renderSidebarContent = (onSelect?: () => void) => (
    <div className="flex h-full flex-col justify-between px-3 py-5">
      <div>
        {/* Bespoke GPU.Boats Hull & Core Brand Mark */}
        <button
          type="button"
          onClick={() => {
            setNav('quickstart');
            onSelect?.();
          }}
          className="mb-8 flex items-center gap-2.5 px-2.5 text-left cursor-pointer group"
        >
          <span className="relative flex h-6.5 w-6.5 shrink-0 items-center justify-center rounded-[7px] border border-hairline bg-surface shadow-xs transition-all duration-200 group-hover:border-brand/50 group-hover:scale-[1.03]">
            <BrandMark
              className="h-4 w-4"
              beaconClassName={
                activeWorkloadCount > 0
                  ? 'fill-brand'
                  : enabled && !networkError
                    ? 'fill-ok'
                    : 'fill-brand'
              }
            />
          </span>
          <BrandWordmark size="sm" />
        </button>

        {/* Flat 7 Top-Level Navigation Items */}
        <nav className="space-y-0.5" aria-label="Main Navigation" data-testid="main-sidebar-nav">
          {navItems.map((item) => {
            const active = nav === item.key;
            return (
              <button
                key={item.key}
                type="button"
                data-nav-key={item.key}
                onClick={() => {
                  setNav(item.key);
                  setAnchorPopoverOpen(false);
                  onSelect?.();
                }}
                className={`relative flex w-full items-center justify-between rounded-lg px-3 py-2.5 text-[14.5px] transition-colors cursor-pointer ${
                  active
                    ? 'bg-brand-soft font-medium text-ink'
                    : 'text-muted hover:bg-subtle/70 hover:text-ink'
                }`}
              >
                {active && (
                  <span className="absolute left-0 top-1.5 bottom-1.5 w-[2.5px] rounded-r bg-brand" />
                )}
                <span className="truncate">{item.label}</span>
                {item.count !== undefined && (
                  <span className="ml-2 font-mono text-sm text-muted tabular">
                    {item.count}
                  </span>
                )}
              </button>
            );
          })}
        </nav>
      </div>

      {/* Bottom Calm CU & Idle Anchor (V03) */}
      <div className="relative pt-4">
        {anchorPopoverOpen && enabled && (
          <div className="absolute bottom-full left-0 right-0 mb-2 rounded-2xl border border-hairline bg-surface p-3.5 shadow-popover space-y-2.5 z-30 animate-popover-in">
            <div className="flex items-center justify-between text-[13px]">
              <span className="font-medium text-ink">
                {locale === 'zh' ? '已接入算力平台' : 'Compute Platforms'}
              </span>
              <button
                type="button"
                onClick={() => setAnchorPopoverOpen(false)}
                className="text-muted hover:text-ink cursor-pointer"
                aria-label="Close"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
            {accounts.length === 0 ? (
              <p className="text-[13px] text-muted">
                {locale === 'zh' ? '暂未登记账号' : 'No accounts registered'}
              </p>
            ) : (
              <div className="space-y-1.5 max-h-40 overflow-y-auto">
                {accounts.map((acc) => (
                  <div
                    key={acc.id}
                    className="flex items-center justify-between gap-2 rounded-lg bg-subtle/60 px-2.5 py-1.5 text-[13px]"
                  >
                    <span className="truncate font-medium text-ink" title={acc.label}>
                      {acc.id}
                    </span>
                    <span className="shrink-0 font-mono text-secondary tabular">
                      {formatAccountBalance(acc, providers, locale, 1)}
                    </span>
                  </div>
                ))}
              </div>
            )}
            <div className="flex items-center justify-between gap-1.5 border-t border-hairline pt-2 text-[13px]">
              <button
                type="button"
                onClick={() => {
                  setAnchorPopoverOpen(false);
                  setNav('accounts');
                  onSelect?.();
                }}
                className="text-brand hover:underline cursor-pointer"
              >
                {locale === 'zh' ? '管理算力平台' : 'Platforms'}
              </button>
              <button
                type="button"
                onClick={() => {
                  setAnchorPopoverOpen(false);
                  setNav('security');
                  onSelect?.();
                }}
                className="text-muted hover:text-ink cursor-pointer"
              >
                {locale === 'zh' ? '账户安全' : 'Security'}
              </button>
            </div>
          </div>
        )}

        <button
          type="button"
          onClick={() => setAnchorPopoverOpen((v) => !v)}
          data-testid="sidebar-cu-anchor"
          className="flex w-full items-center gap-2 rounded-full border border-hairline bg-surface px-3.5 py-2 text-left text-sm shadow-xs transition-all duration-150 hover:border-border-strong active:scale-[0.985] cursor-pointer"
        >
          <span className="relative flex h-2 w-2 shrink-0 items-center justify-center">
            {activeWorkloadCount > 0 && enabled && !networkError && (
              <span className="absolute inset-0 rounded-full bg-brand animate-status-halo" />
            )}
            <span
              className={`relative h-2 w-2 rounded-full ${
                networkError
                  ? 'bg-danger'
                  : activeWorkloadCount > 0
                    ? 'bg-brand'
                    : 'bg-ok'
              }`}
            />
          </span>
          <span className="truncate font-mono text-[13px] font-medium text-ink tabular">
            {networkError
              ? t.auth.networkError
              : groupedBalances.summaryText
                ? `${groupedBalances.summaryText} · ${
                    activeWorkloadCount > 0
                      ? locale === 'zh'
                        ? `${activeWorkloadCount} 运行中`
                        : `${activeWorkloadCount} active`
                      : locale === 'zh'
                        ? '休眠'
                        : 'Idle'
                  }`
                : activeWorkloadCount > 0
                  ? locale === 'zh'
                    ? `${activeWorkloadCount} 运行中`
                    : `${activeWorkloadCount} active`
                  : locale === 'zh'
                    ? '在线 · 休眠'
                    : 'Online · Idle'}
          </span>
        </button>

        <div className="mt-2 flex items-center justify-between px-2 text-sm text-muted">
          <span>
            {activeWorkloadCount > 0
              ? locale === 'zh'
                ? '跑完自动释放回 0 CU'
                : 'Auto-releases to 0 CU'
              : locale === 'zh'
                ? '闲置 0 消耗'
                : '0 CU when idle'}
          </span>
          <button
            type="button"
            onClick={() => setShortcutsOpen(true)}
            className="inline-flex items-center gap-0.5 rounded px-1 py-0.5 font-mono text-xs text-muted hover:bg-subtle hover:text-ink cursor-pointer"
            title={locale === 'zh' ? '键盘快捷键 (?)' : 'Keyboard Shortcuts (?)'}
          >
            <Keyboard className="h-3 w-3" />
            <span>?</span>
          </button>
        </div>
      </div>
    </div>
  );

  if (authPhase === 'loading') {
    return (
      <div className="min-h-screen bg-zen-canvas text-ink flex items-center justify-center p-6">
        <div className="flex items-center gap-2.5 rounded-full border border-hairline bg-surface px-4 py-2.5 text-sm text-secondary shadow-xs">
          <CircleNotch className="h-4 w-4 animate-spin text-brand" />
          <span>{locale === 'zh' ? '正在检查登录会话...' : 'Checking session...'}</span>
        </div>
      </div>
    );
  }

  if (authPhase === 'boot_error') {
    return (
      <div className="min-h-screen bg-zen-canvas text-ink flex items-center justify-center p-6">
        <Card className="w-full max-w-md p-6 space-y-4">
          <ErrorNotice
            title={locale === 'zh' ? '无法连接控制平面服务' : 'Control Plane Unreachable'}
            message={
              bootError ??
              (locale === 'zh'
                ? '请确认后端服务正在运行后重试。'
                : 'Verify that the Control Plane backend is running and retry.')
            }
          />
          <div className="flex justify-end">
            <Button variant="primary" size="sm" onClick={() => void bootstrapAuth()}>
              <ArrowsClockwise className="h-3.5 w-3.5" />
              {locale === 'zh' ? '重新连接' : 'Retry'}
            </Button>
          </div>
        </Card>
      </div>
    );
  }

  if (authPhase === 'unauthenticated' || !authUser) {
    return (
      <AuthScreen
        client={client}
        status={
          authStatus ?? {
            needs_setup: false,
            authenticated: false,
            altcha_enabled: true,
            transport_secure: true,
            setup_requires_token: false,
            has_existing_api_keys: false,
            allow_insecure_http_auth: false,
          }
        }
        locale={locale}
        dark={dark}
        onToggleLocale={() => setLocale((l) => (l === 'zh' ? 'en' : 'zh'))}
        onToggleDark={() => setDark((d) => !d)}
        onAuthenticated={handleAuthenticated}
      />
    );
  }

  return (
    <div className="min-h-screen bg-zen-canvas text-ink flex">
      {/* Desktop Left Invisible Rail (V03 — 208px transparent rail with 1px hairline) */}
      <aside className="hidden lg:block w-[224px] shrink-0 border-r border-hairline bg-canvas/80 sticky top-0 h-screen">
        {renderSidebarContent()}
      </aside>

      {/* Mobile Drawer Sidebar */}
      {mobileNavOpen && (
        <div
          className="fixed inset-0 z-40 flex lg:hidden bg-black/40 backdrop-blur-[1px]"
          onClick={(e) => {
            if (e.target === e.currentTarget) setMobileNavOpen(false);
          }}
        >
          <aside className="w-64 max-w-[82vw] h-full bg-surface border-r border-hairline shadow-popover">
            {renderSidebarContent(() => setMobileNavOpen(false))}
          </aside>
        </div>
      )}

      {/* Main Content Shell */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Whisper-Quiet Top Utility Strip */}
        <header
          className={`sticky top-0 z-30 px-4 sm:px-8 flex items-center justify-between gap-3 bg-canvas/85 backdrop-blur-md ${
            nav === 'quickstart' ||
            nav === 'endpoints' ||
            nav === 'accounts' ||
            nav === 'integrations' ||
            nav === 'security'
              ? 'h-12'
              : 'h-14 border-b border-hairline/70'
          }`}
        >
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileNavOpen(true)}
              aria-label="Open navigation"
              className="lg:hidden rounded-lg border border-hairline bg-surface p-1.5 text-muted hover:bg-subtle hover:text-ink cursor-pointer"
            >
              <List className="h-4 w-4" />
            </button>
            {nav !== 'quickstart' &&
              nav !== 'endpoints' &&
              nav !== 'accounts' &&
              nav !== 'integrations' &&
              nav !== 'security' && (
              <div className="min-w-0">
                <h1 className="truncate text-base font-semibold tracking-tight text-ink">
                  {t.titles[nav]}
                </h1>
                <p className="hidden sm:block truncate text-[13px] text-muted">
                  {t.subtitles[nav]}
                </p>
              </div>
            )}
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            {/* Authenticated User Capsule & Security Menu */}
            <div className="relative" ref={userMenuRef}>
              <button
                type="button"
                data-testid="user-menu-trigger"
                onClick={() => setUserMenuOpen((v) => !v)}
                className="inline-flex h-9 items-center gap-2 rounded-full border border-hairline bg-surface pl-1.5 pr-2.5 text-sm font-medium text-ink hover:border-border-strong transition-colors cursor-pointer"
              >
                <span className="flex h-6 w-6 items-center justify-center rounded-full bg-brand-soft text-xs font-semibold text-brand uppercase">
                  {(authUser.display_name || authUser.username).slice(0, 1)}
                </span>
                <span className="max-w-[120px] truncate text-[13.5px]">
                  {authUser.display_name}
                </span>
                <span className="hidden sm:inline-flex rounded-md bg-subtle px-1.5 py-0.5 font-mono text-[11px] text-muted">
                  {authUser.role === 'admin'
                    ? locale === 'zh'
                      ? '管理员'
                      : 'Admin'
                    : locale === 'zh'
                      ? '成员'
                      : 'Member'}
                </span>
                <CaretDown className="h-3.5 w-3.5 text-muted" />
              </button>

              {userMenuOpen && (
                <div
                  data-testid="user-menu-dropdown"
                  className="absolute right-0 mt-2 w-56 rounded-2xl border border-hairline bg-surface p-1.5 shadow-popover z-40 animate-popover-in"
                >
                  <div className="px-3 py-2 border-b border-hairline/70">
                    <div className="text-sm font-semibold text-ink truncate">
                      {authUser.display_name}
                    </div>
                    <div className="font-mono text-xs text-muted truncate">
                      @{authUser.username} · {authUser.role}
                    </div>
                  </div>
                  <div className="py-1">
                    <button
                      type="button"
                      data-testid="user-menu-security"
                      onClick={() => {
                        setUserMenuOpen(false);
                        setNav('security');
                      }}
                      className="flex w-full items-center gap-2 rounded-xl px-3 py-2 text-left text-[13.5px] text-secondary hover:bg-subtle hover:text-ink cursor-pointer"
                    >
                      <ShieldCheck className="h-4 w-4 text-brand" weight="duotone" />
                      <span>
                        {hasAdminScope
                          ? locale === 'zh'
                            ? '团队与安全'
                            : 'Team & Security'
                          : locale === 'zh'
                            ? '账户安全与改密'
                            : 'Account Security'}
                      </span>
                    </button>
                    <button
                      type="button"
                      data-testid="user-menu-logout-all"
                      onClick={() => void handleLogoutAll()}
                      className="flex w-full items-center gap-2 rounded-xl px-3 py-2 text-left text-[13.5px] text-secondary hover:bg-subtle hover:text-ink cursor-pointer"
                    >
                      <SignOut className="h-4 w-4 text-muted" />
                      <span>{locale === 'zh' ? '全部设备下线' : 'Sign Out All Devices'}</span>
                    </button>
                  </div>
                  <div className="border-t border-hairline/70 pt-1">
                    <button
                      type="button"
                      data-testid="user-menu-logout"
                      onClick={() => void handleLogout()}
                      className="flex w-full items-center gap-2 rounded-xl px-3 py-2 text-left text-[13.5px] text-danger hover:bg-danger-soft/60 cursor-pointer"
                    >
                      <SignOut className="h-4 w-4" />
                      <span>{locale === 'zh' ? '退出登录' : 'Sign Out'}</span>
                    </button>
                  </div>
                </div>
              )}
            </div>

            {enabled && (
              <button
                type="button"
                onClick={() => void refreshAll()}
                aria-label={t.actions.refresh}
                title={t.actions.refresh}
                className="flex h-9 w-9 items-center justify-center rounded-full border border-transparent text-muted hover:border-hairline hover:bg-surface hover:text-ink transition-colors cursor-pointer"
              >
                <ArrowsClockwise
                  className={`h-3.5 w-3.5 transition-transform ${
                    isFetchingAny ? 'animate-spin text-brand' : ''
                  }`}
                />
              </button>
            )}

            <button
              type="button"
              onClick={() => setLocale(locale === 'zh' ? 'en' : 'zh')}
              className="h-9 rounded-full border border-transparent px-3 font-mono text-[13px] font-medium text-muted hover:border-hairline hover:bg-surface hover:text-ink transition-colors cursor-pointer"
            >
              {locale === 'zh' ? 'EN' : '中文'}
            </button>

            <button
              type="button"
              onClick={() => setDark((d) => !d)}
              aria-label="Toggle theme"
              className="flex h-9 w-9 items-center justify-center rounded-full border border-transparent text-muted hover:border-hairline hover:bg-surface hover:text-ink transition-colors cursor-pointer"
            >
              {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </header>

        {/* Main Workspace Canvas — Calm Centered Reading Width */}
        <main
          className={`flex-1 w-full mx-auto space-y-5 ${
            nav === 'studio'
              ? 'max-w-[1680px] px-3 sm:px-6 pt-2 pb-44'
              : nav === 'quickstart'
                ? 'max-w-[1080px] px-4 sm:px-8 pt-1 pb-6'
                : nav === 'endpoints' || nav === 'accounts' || nav === 'integrations' || nav === 'security'
                  ? 'max-w-[1040px] px-4 sm:px-8 pt-2 pb-10'
                  : 'max-w-[1200px] px-4 sm:px-8 pt-6 pb-14'
          }`}
        >
          {/* Toast Notification (aria-live polite) */}
          <div aria-live="polite" aria-atomic="true">
          {toast && (
            <div
              className={`flex items-center justify-between gap-3 rounded-lg border px-4 py-2.5 text-sm font-medium animate-panel ${
                toast.tone === 'ok'
                  ? 'border-ok/30 bg-ok-soft text-ok'
                  : 'border-danger/30 bg-danger-soft text-danger'
              }`}
            >
              <span className="flex items-center gap-2 min-w-0">
                {toast.tone === 'ok' ? (
                  <CheckCircle className="h-4 w-4 shrink-0" weight="fill" />
                ) : (
                  <WarningCircle className="h-4 w-4 shrink-0" weight="fill" />
                )}
                <span className="truncate">{toast.msg}</span>
              </span>
              <button
                type="button"
                onClick={() => setToast(null)}
                aria-label={locale === 'zh' ? '关闭提示' : 'Dismiss notification'}
                className="rounded p-0.5 hover:opacity-75 cursor-pointer"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          )}
          </div>

          {/* Persistent Inline Operational Error (copyable & dismissible) */}
          {opError && (
            <ErrorNotice
              title={opError.title}
              message={opError.detail}
              copyableText={opError.detail}
              onDismiss={() => setOpError(null)}
            />
          )}

          {/* Non-fatal Polling Error (keeps last known good data) */}
          {enabled && !networkError && (jobsQ.isError || runtimesQ.isError) && (
            <ErrorNotice
              title={
                locale === 'zh'
                  ? '后台刷新失败（当前展示最近一次成功的数据）'
                  : 'Background refresh failed (showing last known data)'
              }
              message={
                (jobsQ.error instanceof Error ? jobsQ.error.message : '') ||
                (runtimesQ.error instanceof Error ? runtimesQ.error.message : '') ||
                'Unknown error'
              }
              action={
                <Button variant="secondary" size="sm" onClick={() => void refreshAll()}>
                  {locale === 'zh' ? '重试刷新' : 'Retry'}
                </Button>
              }
            />
          )}

          {/* Network Error Notice */}
          {networkError && (
            <ErrorNotice
              title={locale === 'zh' ? '无法连接到控制平面服务' : 'Control Plane Unreachable'}
              message={networkError}
              action={
                <Button variant="secondary" size="sm" onClick={() => void refreshAll()}>
                  {locale === 'zh' ? '重试连接' : 'Retry'}
                </Button>
              }
            />
          )}

          <>
              {/* QUICK START */}
              {nav === 'quickstart' && (
                <QuickStartView
                  client={client}
                  locale={locale}
                  connected={enabled}
                  hasAdminScope={hasAdminScope}
                  isLoading={coreLoading}
                  isError={Boolean(networkError)}
                  draft={qsDraft}
                  draftRestored={draftRestored}
                  onDraftChange={updateQsDraft}
                  onResetDraft={() => resetQsDraft()}
                  accounts={accounts}
                  runtimes={runtimes}
                  providers={providers}
                  templates={templates}
                  presets={presets}
                  recentJobs={jobs}
                  onNotify={notify}
                  onRefresh={refreshAll}
                  onInspectJob={(jid) => setSelectedJobId(jid)}
                  onDeployAsEndpoint={(pf) => {
                    setEndpointPrefill(pf);
                    setNav('endpoints');
                  }}
                />
              )}

              {/* IMAGE STUDIO */}
              {nav === 'studio' && (
                <ImageStudioView
                  client={client}
                  locale={locale}
                  canManageEndpoints={canManageEndpoints}
                  accounts={accounts}
                  providers={providers}
                  endpoints={endpoints}
                  onNotify={notify}
                  onRefresh={refreshAll}
                />
              )}

              {/* ENDPOINTS */}
              {nav === 'endpoints' && (
                <EndpointsView
                  client={client}
                  locale={locale}
                  hasAdminScope={canManageEndpoints}
                  isAdmin={hasAdminScope}
                  accounts={accounts}
                  providers={providers}
                  endpoints={endpoints.filter((e) => !e.studio_managed)}
                  prefill={endpointPrefill}
                  onConsumePrefill={() => setEndpointPrefill(null)}
                  isLoading={endpointsQ.isLoading}
                  onNotify={notify}
                  onRefresh={refreshAll}
                />
              )}

              {/* INTEGRATIONS (Admin Only) */}
              {nav === 'integrations' && hasAdminScope && (
                <IntegrationsView
                  client={client}
                  sessionKey={sessionKey}
                  locale={locale}
                  hasAdminScope={hasAdminScope}
                  endpoints={endpoints}
                  onNotify={notify}
                  onNavigate={(target) => setNav(target)}
                />
              )}

              {/* TEAM & SECURITY */}
              {nav === 'security' && (
                <TeamSecurityView
                  client={client}
                  locale={locale}
                  currentUser={authUser}
                  scopes={authScopes}
                  hasAdminScope={hasAdminScope}
                  onPasswordRotated={handlePasswordRotated}
                  onLogoutAll={handleLogoutAll}
                  onNotify={notify}
                />
              )}

              {/* OVERVIEW */}
              {nav === 'overview' && (
                <div className="space-y-5 animate-panel">
                  <ResourceStrip
                    locale={locale}
                    connected={enabled}
                    isLoading={coreLoading}
                    isError={Boolean(networkError)}
                    accounts={accounts}
                    runtimes={runtimes}
                    jobs={jobs}
                    providers={providers}
                  />

                  <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
                    <div className="xl:col-span-7 space-y-5">
                      {/* Recent Jobs Ledger */}
                      <Card className="overflow-hidden">
                        <div className="flex items-center justify-between border-b border-hairline px-4 py-3">
                          <h2 className="text-sm font-semibold text-ink">
                            {locale === 'zh' ? '近期任务记录' : 'Recent Compute Ledger'}
                          </h2>
                          <span className="font-mono text-[13px] text-muted tabular">
                            {totalJobsCount} {locale === 'zh' ? '条' : 'total'}
                          </span>
                        </div>
                        {jobsQ.isLoading ? (
                          <div className="p-5 space-y-2.5">
                            <div className="h-9 rounded bg-subtle animate-pulse" />
                            <div className="h-9 rounded bg-subtle animate-pulse" />
                          </div>
                        ) : jobs.length === 0 ? (
                          <EmptyState
                            compact
                            icon={<ListBullets className="h-4 w-4" />}
                            title={locale === 'zh' ? '暂无任务记录' : 'No Jobs Yet'}
                            description={t.empty.jobs}
                            action={
                              <Button
                                variant="secondary"
                                size="sm"
                                onClick={() => setNav('quickstart')}
                              >
                                {t.nav.quickstart}
                              </Button>
                            }
                          />
                        ) : (
                          <>
                            <div className="divide-y divide-hairline">
                              {overviewJobsPagination.pageItems.map((job) => (
                                <button
                                  key={job.id}
                                  type="button"
                                  onClick={() => setSelectedJobId(job.id)}
                                  className="w-full px-4 py-3 flex items-center justify-between gap-4 text-left hover:bg-subtle/60 transition-colors cursor-pointer"
                                >
                                  <div className="min-w-0">
                                    <div className="flex items-center gap-2">
                                      <span className="font-mono text-sm font-medium text-ink">
                                        {job.id.slice(0, 8)}
                                      </span>
                                      <span className="truncate text-sm font-medium text-secondary">
                                        {job.template_name ?? 'custom-script'}
                                      </span>
                                    </div>
                                    <div className="mt-0.5 font-mono text-[13px] text-muted tabular">
                                      {String(job.payload.accelerator ?? 'CPU')} · est.{' '}
                                      {job.estimated_cu.toFixed(3)} CU ·{' '}
                                      {formatCleanupState(job.runtime_cleanup_state, locale)}
                                    </div>
                                  </div>
                                  <Badge tone={statusToTone(job.status)} mono={false}>
                                    {formatJobStatus(job.status, locale)}
                                  </Badge>
                                </button>
                              ))}
                            </div>
                            <Pagination
                              page={overviewJobsPagination.page}
                              pageSize={overviewJobsPagination.pageSize}
                              totalItems={overviewJobsPagination.totalItems}
                              onPageChange={overviewJobsPagination.setPage}
                              onPageSizeChange={overviewJobsPagination.setPageSize}
                              pageSizeOptions={overviewJobsPagination.pageSizeOptions}
                              locale={locale}
                              variant="footer"
                              compact
                              testId="pagination-overview-jobs"
                            />
                          </>
                        )}
                      </Card>

                      {/* Rate Reference (Unified with GPU_CU_PER_HOUR) */}
                      <Card className="px-5 py-4">
                        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline pb-3">
                          <h2 className="text-sm font-semibold text-ink">
                            {locale === 'zh'
                              ? 'Colab 加速器参考费率'
                              : 'Colab Accelerator Rate Reference'}
                          </h2>
                          <span className="font-mono text-[13px] text-muted">
                            {locale === 'zh' ? '实际扣费以 Google 实时计费为准' : 'Live metering by Google'}
                          </span>
                        </div>
                        <div className="mt-3 grid grid-cols-2 sm:grid-cols-5 gap-3 font-mono text-sm tabular">
                          {(
                            [
                              { key: 'CPU', label: 'CPU' },
                              { key: 'T4', label: 'NVIDIA T4' },
                              { key: 'L4', label: 'NVIDIA L4' },
                              { key: 'G4', label: 'NVIDIA G4 96G' },
                              { key: 'A100', label: 'NVIDIA A100' },
                            ] as const
                          ).map((item) => (
                            <div key={item.key}>
                              <div className="text-[13px] text-muted">{item.label}</div>
                              <div className="mt-0.5 font-medium text-ink">
                                {(GPU_CU_PER_HOUR[item.key] ?? 0).toFixed(2)} CU/hr
                              </div>
                              <div className="text-xs text-muted">{formatEst15MinCu(item.key)}</div>
                            </div>
                          ))}
                        </div>
                      </Card>
                    </div>

                    {/* Right Column: Live A2UI Dynamic Surface */}
                    <div className="xl:col-span-5">
                      <A2UISurface
                        surface={overviewSurface}
                        locale={locale}
                        onDataChange={(k, v) =>
                          setOverviewData((prev) => ({ ...prev, [k]: v }))
                        }
                        onAction={handleA2UIAction}
                        busyActionId={busyAction}
                      />
                    </div>
                  </div>
                </div>
              )}

              {/* JOBS */}
              {nav === 'jobs' && (
                <div className="space-y-4 animate-panel">
                  {/* Filter & Search Bar */}
                  <Card className="p-4">
                    <div className="flex flex-wrap items-center gap-2.5">
                      <div className="relative flex-1 min-w-[180px]">
                        <MagnifyingGlass className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                        <input
                          ref={jobSearchRef}
                          value={jobSearch}
                          maxLength={200}
                          onChange={(e) => setJobSearch(e.target.value)}
                          placeholder={
                            locale === 'zh'
                              ? '搜索 Job ID / 模板 / 账号（按 / 聚焦）'
                              : 'Search Job ID, template, account (press /)'
                          }
                          aria-label={locale === 'zh' ? '搜索计算任务' : 'Search jobs'}
                          className="h-10 w-full rounded-xl border border-hairline bg-canvas pl-8 pr-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors"
                        />
                      </div>

                      <div className="relative">
                        <select
                          value={jobStatusFilter}
                          onChange={(e) => setJobStatusFilter(e.target.value)}
                          aria-label={locale === 'zh' ? '按状态筛选' : 'Filter by status'}
                          className="h-10 appearance-none rounded-xl border border-hairline bg-canvas pl-3 pr-7 text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors cursor-pointer"
                        >
                          <option value="all">{locale === 'zh' ? '全部状态' : 'All Status'}</option>
                          {[
                            'queued',
                            'provisioning',
                            'running',
                            'succeeded',
                            'failed',
                            'cancelled',
                            'interrupted',
                            'unknown',
                          ].map((st) => (
                            <option key={st} value={st}>
                              {formatJobStatus(st, locale)}
                            </option>
                          ))}
                        </select>
                        <CaretDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                      </div>

                      <div className="relative">
                        <select
                          value={jobAccountFilter}
                          onChange={(e) => setJobAccountFilter(e.target.value)}
                          aria-label={locale === 'zh' ? '按账号筛选' : 'Filter by account'}
                          className="h-10 appearance-none rounded-xl border border-hairline bg-canvas pl-3 pr-7 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors cursor-pointer"
                        >
                          <option value="all">{locale === 'zh' ? '全部账号' : 'All Accounts'}</option>
                          {accounts.map((a) => (
                            <option key={a.id} value={a.id}>
                              {a.id}
                            </option>
                          ))}
                        </select>
                        <CaretDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                      </div>

                      <div className="relative">
                        <select
                          value={jobTemplateFilter}
                          onChange={(e) => setJobTemplateFilter(e.target.value)}
                          aria-label={locale === 'zh' ? '按模板筛选' : 'Filter by template'}
                          className="h-10 appearance-none rounded-xl border border-hairline bg-canvas pl-3 pr-7 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors cursor-pointer"
                        >
                          <option value="all">{locale === 'zh' ? '全部模板' : 'All Templates'}</option>
                          {templates.map((tpl) => (
                            <option key={tpl.name} value={tpl.name}>
                              {tpl.name}
                            </option>
                          ))}
                        </select>
                        <CaretDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                      </div>

                      <span className="ml-auto font-mono text-[13px] text-muted tabular">
                        {jobsPageTotal}/{totalJobsCount}
                        {jobsPageQ.dataUpdatedAt > 0 &&
                          ` · ${new Date(jobsPageQ.dataUpdatedAt).toLocaleTimeString()}`}
                      </span>
                    </div>
                  </Card>

                  <Card className="overflow-hidden">
                    {jobsPageQ.isLoading && !jobsPageQ.data ? (
                      <div className="p-5 space-y-2.5">
                        <div className="h-10 rounded bg-subtle animate-pulse" />
                        <div className="h-10 rounded bg-subtle animate-pulse" />
                      </div>
                    ) : jobsPageQ.isError && !jobsPageQ.data ? (
                      <EmptyState
                        icon={<WarningCircle className="h-5 w-5 text-danger" />}
                        title={
                          locale === 'zh' ? '任务列表加载失败' : 'Failed to Load Compute Jobs'
                        }
                        description={
                          jobsPageQ.error instanceof Error
                            ? jobsPageQ.error.message
                            : String(jobsPageQ.error)
                        }
                        action={
                          <Button variant="secondary" onClick={() => void jobsPageQ.refetch()}>
                            {locale === 'zh' ? '重试加载' : 'Retry'}
                          </Button>
                        }
                      />
                    ) : pagedJobs.length === 0 ? (
                      <EmptyState
                        icon={<ListBullets className="h-5 w-5" />}
                        title={
                          totalJobsCount === 0
                            ? locale === 'zh'
                              ? '暂无计算任务'
                              : 'No Compute Jobs'
                            : locale === 'zh'
                              ? '无匹配的任务记录'
                              : 'No Matching Jobs'
                        }
                        description={
                          totalJobsCount === 0
                            ? t.empty.jobs
                            : locale === 'zh'
                              ? '请调整上方筛选条件或清空搜索关键词。'
                              : 'Adjust your filters or clear the search query.'
                        }
                        action={
                          totalJobsCount === 0 ? (
                            <Button variant="primary" onClick={() => setNav('quickstart')}>
                              {t.nav.quickstart}
                            </Button>
                          ) : (
                            <Button
                              variant="secondary"
                              onClick={() => {
                                setJobSearch('');
                                setDebouncedJobSearch('');
                                setJobStatusFilter('all');
                                setJobAccountFilter('all');
                                setJobTemplateFilter('all');
                                setJobPage(1);
                              }}
                            >
                              {locale === 'zh' ? '重置筛选' : 'Reset Filters'}
                            </Button>
                          )
                        }
                      />
                    ) : (
                      <>
                        {/* Mobile Vertical Card List (< md) */}
                        <div className="divide-y divide-hairline md:hidden">
                          {pagedJobs.map((job) => (
                            <div key={job.id} className="p-4 space-y-2">
                              <div className="flex items-center justify-between gap-2">
                                <button
                                  type="button"
                                  onClick={() => setSelectedJobId(job.id)}
                                  className="font-mono text-sm font-semibold text-brand hover:underline cursor-pointer"
                                >
                                  {job.id.slice(0, 8)} · {job.template_name ?? 'custom-script'}
                                </button>
                                <Badge tone={statusToTone(job.status)} mono={false}>
                                  {formatJobStatus(job.status, locale)}
                                </Badge>
                              </div>
                              <div className="flex flex-wrap items-center justify-between gap-2 text-sm text-muted font-mono tabular">
                                <span>
                                  {String(job.payload.accelerator ?? 'CPU')} ·{' '}
                                  {job.estimated_cu.toFixed(3)} CU
                                </span>
                                <Badge tone={statusToTone(job.runtime_cleanup_state)} mono={false}>
                                  {formatCleanupState(job.runtime_cleanup_state, locale)}
                                </Badge>
                              </div>
                            </div>
                          ))}
                        </div>

                        {/* Desktop Table (>= md) */}
                        <div className="hidden md:block overflow-x-auto">
                          <table className="w-full text-left text-sm">
                            <thead className="border-b border-hairline bg-subtle/40 text-muted">
                              <tr>
                                <th className="px-5 py-3 font-medium">Job ID</th>
                                <th className="px-5 py-3 font-medium">
                                  {locale === 'zh' ? '模板' : 'Template'}
                                </th>
                                <th className="px-5 py-3 font-medium">
                                  {locale === 'zh' ? '加速器' : 'Accelerator'}
                                </th>
                                <th className="px-5 py-3 font-medium">
                                  {locale === 'zh' ? '状态' : 'Status'}
                                </th>
                                <th className="px-5 py-3 font-medium">
                                  {locale === 'zh' ? '释放审计' : 'Cleanup'}
                                </th>
                                <th className="px-5 py-3 font-medium text-right">
                                  {locale === 'zh' ? '预估 CU' : 'Est. CU'}
                                </th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-hairline">
                              {pagedJobs.map((job) => (
                                <tr
                                  key={job.id}
                                  onClick={() => setSelectedJobId(job.id)}
                                  className="group hover:bg-subtle/55 transition-colors cursor-pointer"
                                >
                                  <td className="px-5 py-3.5 font-mono font-medium">
                                    <button
                                      type="button"
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        setSelectedJobId(job.id);
                                      }}
                                      className="text-brand group-hover:underline cursor-pointer"
                                    >
                                      {job.id.slice(0, 8)}
                                    </button>
                                  </td>
                                  <td className="px-5 py-3.5 font-medium text-secondary">
                                    {job.template_name ?? 'custom-script'}
                                  </td>
                                  <td className="px-5 py-3.5 font-mono text-muted">
                                    {String(job.payload.accelerator ?? 'CPU')}
                                  </td>
                                  <td className="px-5 py-3.5">
                                    <Badge tone={statusToTone(job.status)} mono={false}>
                                      {formatJobStatus(job.status, locale)}
                                    </Badge>
                                  </td>
                                  <td className="px-5 py-3.5">
                                    <Badge
                                      tone={statusToTone(job.runtime_cleanup_state)}
                                      mono={false}
                                    >
                                      {formatCleanupState(job.runtime_cleanup_state, locale)}
                                    </Badge>
                                  </td>
                                  <td className="px-5 py-3.5 text-right font-mono text-ink tabular">
                                    <span className="inline-flex items-center justify-end gap-2">
                                      <span>{job.estimated_cu.toFixed(3)}</span>
                                      <CaretRight className="h-3 w-3 text-muted opacity-0 transition-all duration-150 group-hover:opacity-100 group-hover:translate-x-0.5" />
                                    </span>
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>

                        <Pagination
                          page={jobPage}
                          pageSize={jobPageSize}
                          totalItems={jobsPageTotal}
                          onPageChange={setJobPage}
                          onPageSizeChange={(nextSize) => {
                            setJobPageSize(nextSize);
                            setJobPage(1);
                          }}
                          pageSizeOptions={TABLE_PAGE_SIZES}
                          locale={locale}
                          variant="footer"
                          testId="pagination-jobs"
                        />
                      </>
                    )}
                  </Card>
                </div>
              )}

              {/* RUNTIMES */}
              {nav === 'runtimes' && (
                <Card className="overflow-hidden animate-panel">
                  {runtimesQ.isLoading ? (
                    <div className="p-5 space-y-2.5">
                      <div className="h-12 rounded bg-subtle animate-pulse" />
                      <div className="h-12 rounded bg-subtle animate-pulse" />
                    </div>
                  ) : runtimes.length === 0 ? (
                    <EmptyState
                      icon={<Cpu className="h-5 w-5" />}
                      title={locale === 'zh' ? '暂无运行实例' : 'No Active Runtimes'}
                      description={t.empty.runtimes}
                    />
                  ) : (
                    <>
                      <div className="divide-y divide-hairline">
                        {runtimesPagination.pageItems.map((rt) => (
                          <div
                            key={rt.id}
                            className="px-4 py-3.5 flex flex-wrap items-center justify-between gap-4"
                          >
                            <div className="min-w-0">
                              <div className="flex items-center gap-2">
                                <span className="font-mono text-sm font-semibold text-ink truncate">
                                  {rt.provider_runtime_id ?? rt.attempt_token}
                                </span>
                                <Badge tone="neutral">{rt.accelerator}</Badge>
                              </div>
                              <div className="mt-1 font-mono text-[13px] text-muted">
                                account: {rt.account_id} · token: {rt.attempt_token}
                              </div>
                            </div>
                            <div className="flex items-center gap-2.5">
                              <Badge tone={statusToTone(rt.state)} mono={false}>
                                {formatRuntimeState(rt.state, locale)}
                              </Badge>
                              {rt.state !== 'stopped' && canStopVisibleRuntime && (
                                <Button
                                  variant="danger"
                                  size="sm"
                                  disabled={rt.state === 'stopping'}
                                  onClick={async () => {
                                    try {
                                      const updatedRt = await client.stopRuntime(rt.id);
                                      if (updatedRt.state === 'stopped') {
                                        notify(
                                          'ok',
                                          locale === 'zh'
                                            ? `已确认释放 ${rt.attempt_token}`
                                            : `Stopped ${rt.attempt_token}`
                                        );
                                      } else if (updatedRt.state === 'stopping') {
                                        notify(
                                          'ok',
                                          locale === 'zh'
                                            ? `已提交停止指令，等待远端确认释放 ${rt.attempt_token}`
                                            : `Stop requested for ${rt.attempt_token}; awaiting confirmed release`
                                        );
                                      } else {
                                        notify(
                                          'danger',
                                          locale === 'zh'
                                            ? `远端释放尚未确认 (${updatedRt.state})：${rt.attempt_token}`
                                            : `Release unconfirmed (${updatedRt.state}): ${rt.attempt_token}`
                                        );
                                      }
                                      await refreshAll();
                                    } catch (err) {
                                      notify(
                                        'danger',
                                        err instanceof Error ? err.message : String(err)
                                      );
                                    }
                                  }}
                                >
                                  {rt.state === 'stopping'
                                    ? locale === 'zh'
                                      ? '停止中…'
                                      : 'Stopping…'
                                    : t.actions.stop}
                                </Button>
                              )}
                            </div>
                          </div>
                        ))}
                      </div>
                      <Pagination
                        page={runtimesPagination.page}
                        pageSize={runtimesPagination.pageSize}
                        totalItems={runtimesPagination.totalItems}
                        onPageChange={runtimesPagination.setPage}
                        onPageSizeChange={runtimesPagination.setPageSize}
                        pageSizeOptions={runtimesPagination.pageSizeOptions}
                        locale={locale}
                        variant="footer"
                        testId="pagination-runtimes"
                      />
                    </>
                  )}
                </Card>
              )}

              {/* ACCOUNTS */}
              {nav === 'accounts' && (
                <AccountsView
                  client={client}
                  locale={locale}
                  hasAdminScope={hasAdminScope}
                  accounts={accounts}
                  providers={providers}
                  isLoading={accountsQ.isLoading}
                  onNotify={notify}
                  onRefresh={refreshAll}
                  onNavigate={(target) => setNav(target)}
                />
              )}
            </>
        </main>
      </div>

      {/* Lightweight Shortcuts Help Modal */}
      {shortcutsOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="shortcuts-modal-title"
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 backdrop-blur-[2px] p-4"
          onClick={(e) => {
            if (e.target === e.currentTarget) setShortcutsOpen(false);
          }}
        >
          <div
            ref={shortcutsRef}
            className="w-full max-w-sm rounded-2xl border border-hairline bg-surface shadow-popover animate-panel"
          >
            <div className="flex items-center justify-between border-b border-hairline px-5 py-3.5">
              <div className="flex items-center gap-2">
                <Keyboard className="h-4 w-4 text-brand" weight="duotone" />
                <h2 id="shortcuts-modal-title" className="text-[15px] font-semibold text-ink">
                  {locale === 'zh' ? '键盘快捷键' : 'Keyboard Shortcuts'}
                </h2>
              </div>
              <button
                type="button"
                onClick={() => setShortcutsOpen(false)}
                aria-label={locale === 'zh' ? '关闭快捷键弹窗' : 'Close shortcuts'}
                className="rounded-md p-1 text-muted hover:bg-subtle hover:text-ink cursor-pointer"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="p-5 space-y-2.5 text-sm">
              {[
                { key: '/', desc: locale === 'zh' ? '跳转任务列表并聚焦搜索' : 'Jump to Jobs & focus search' },
                { key: 'r', desc: locale === 'zh' ? '刷新当前页面数据' : 'Refresh current data' },
                { key: '?', desc: locale === 'zh' ? '打开 / 关闭快捷键说明' : 'Toggle shortcuts help' },
                { key: 'Esc', desc: locale === 'zh' ? '关闭当前弹窗或抽屉' : 'Close active modal or drawer' },
              ].map((item) => (
                <div
                  key={item.key}
                  className="flex items-center justify-between gap-4 py-1 border-b border-hairline/60 last:border-b-0"
                >
                  <span className="text-secondary">{item.desc}</span>
                  <kbd className="rounded border border-hairline bg-subtle px-2 py-0.5 font-mono text-[13px] font-semibold text-ink">
                    {item.key}
                  </kbd>
                </div>
              ))}
              <p className="pt-1 text-[13px] text-muted">
                {locale === 'zh'
                  ? '输入框聚焦时自动禁用快捷键；计费确认与危险操作不设单键触发。'
                  : 'Disabled while typing in inputs; cost-bearing & destructive actions have no single-key triggers.'}
              </p>
            </div>
          </div>
        </div>
      )}

      {/* Slide-Over Job Inspector Drawer (Incremental Logs + Terminal Artifact Refresh + Safe Reuse) */}
      <JobInspectorDrawer
        job={selectedJob}
        sessionKey={sessionKey}
        client={client}
        locale={locale}
        onClose={() => setSelectedJobId(null)}
        onReuseTemplate={handleReuseJobTemplate}
        onNotify={notify}
        onRefresh={refreshAll}
      />
    </div>
  );
};

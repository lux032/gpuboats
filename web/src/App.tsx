import {
  ArrowsClockwise,
  CaretDown,
  CaretRight,
  CheckCircle,
  Copy,
  Cpu,
  Cube,
  Key,
  Keyboard,
  List,
  ListBullets,
  MagnifyingGlass,
  Moon,
  Plugs,
  PlugsConnected,
  Plus,
  ShieldCheck,
  Sun,
  WarningCircle,
  X,
} from '@phosphor-icons/react';
import { useIsFetching, useQuery, useQueryClient } from '@tanstack/react-query';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import { A2UISurface } from './components/A2UISurface';
import { ConnectionModal, type ConnectionState } from './components/ConnectionModal';
import { EndpointsView } from './components/EndpointsView';
import { IntegrationsView } from './components/IntegrationsView';
import { JobInspectorDrawer } from './components/JobInspectorDrawer';
import {
  DEFAULT_QUICKSTART_DRAFT,
  type EndpointPrefill,
  type QuickStartDraft,
  QuickStartView,
  RECIPES,
} from './components/QuickStartView';
import {
  GRID_PAGE_SIZES,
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
  type A2UIComponentNode,
  A2UIMessageProcessor,
  type A2UISurfaceState,
} from './lib/a2ui';
import {
  ApiClient,
  ApiError,
  type ConnectionProbeResult,
  type JobRecord,
  type TemplateInfo,
  type UsageSnapshot,
} from './lib/api';
import {
  copy,
  formatAccountStatus,
  formatCleanupState,
  formatJobStatus,
  formatRuntimeState,
  type Locale,
} from './lib/i18n';
import { useFocusTrap } from './lib/useFocusTrap';

type NavKey =
  | 'quickstart'
  | 'overview'
  | 'endpoints'
  | 'jobs'
  | 'templates'
  | 'runtimes'
  | 'accounts'
  | 'integrations';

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
  const defaultTemplate = templates[0]?.name ?? 'gpu-smoke-test';

  if (failedJob) {
    proc.processMessage({
      type: 'createSurface',
      surfaceId: 'overview_agent_surface',
      rootId: 'root',
      catalogVersion: 'colab-casa/v1',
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
      catalogVersion: 'colab-casa/v1',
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
            options: templates.length > 0 ? templates.map((t) => t.name) : ['gpu-smoke-test'],
          },
        },
        {
          id: 'f_acc',
          type: 'FormField',
          props: {
            bind: 'accelerator',
            label: locale === 'zh' ? '计算加速器' : 'Accelerator',
            fieldType: 'select',
            options: ['CPU', 'T4', 'L4'],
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

function buildTemplateA2UISurface(
  tpl: TemplateInfo,
  locale: Locale,
  dataModel: Record<string, unknown>
): A2UISurfaceState {
  const proc = new A2UIMessageProcessor();
  const schemaProps = tpl.parameters_schema.properties ?? {};
  const fieldIds: string[] = [];
  const dynamicNodes: A2UIComponentNode[] = [];

  for (const [key, prop] of Object.entries(schemaProps)) {
    const fid = `param_${key}`;
    fieldIds.push(fid);
    const ftype =
      prop.type === 'boolean'
        ? 'boolean'
        : prop.type === 'integer' || prop.type === 'number'
          ? 'number'
          : 'text';
    dynamicNodes.push({
      id: fid,
      type: 'FormField',
      props: {
        bind: key,
        label: key,
        fieldType: ftype,
        placeholder: prop.default !== undefined ? String(prop.default) : `Enter ${key}`,
      },
    });
  }

  const acc = String(dataModel.__accelerator ?? tpl.recommended_accelerators[0] ?? 'T4');
  const timeoutS = Number(dataModel.__timeout ?? tpl.default_timeout_seconds);
  const rate = tpl.estimated_cu_per_hour[acc] ?? 0;
  const estCu = (rate * (timeoutS / 3600)).toFixed(4);

  proc.processMessage({
    type: 'createSurface',
    surfaceId: `template_${tpl.name}`,
    rootId: 'root',
    catalogVersion: 'colab-casa/v1',
    dataModel: {
      __accelerator: acc,
      __timeout: timeoutS,
      __budget: 2.0,
      __estCu: estCu,
      __sha: tpl.content_sha256.slice(0, 16),
      ...dataModel,
    },
    components: [
      {
        id: 'root',
        type: 'Column',
        props: { gap: 'md' },
        children: [
          'hdr',
          'desc',
          'strip',
          'div1',
          'f_acc',
          'f_to',
          'f_budget',
          ...fieldIds,
          'submit',
        ],
      },
      {
        id: 'hdr',
        type: 'Row',
        props: { justify: 'between' },
        children: ['title', 'ver'],
      },
      { id: 'title', type: 'Heading', props: { level: 2, text: tpl.name } },
      { id: 'ver', type: 'Badge', props: { label: `v${tpl.version}`, tone: 'ok' } },
      { id: 'desc', type: 'Text', props: { tone: 'muted', text: tpl.description } },
      {
        id: 'strip',
        type: 'MetricStrip',
        props: {
          items: [
            {
              label: locale === 'zh' ? '预估最大消耗' : 'Est. Max CU',
              value: '$.__estCu',
              unit: 'CU',
            },
            { label: 'SHA-256', value: '$.__sha' },
          ],
        },
      },
      { id: 'div1', type: 'Divider' },
      {
        id: 'f_acc',
        type: 'FormField',
        props: {
          bind: '__accelerator',
          label: locale === 'zh' ? '目标加速器' : 'Accelerator',
          fieldType: 'select',
          options: Object.keys(tpl.estimated_cu_per_hour),
        },
      },
      {
        id: 'f_to',
        type: 'FormField',
        props: {
          bind: '__timeout',
          label: locale === 'zh' ? '超时（秒）' : 'Timeout (seconds)',
          fieldType: 'number',
        },
      },
      {
        id: 'f_budget',
        type: 'FormField',
        props: {
          bind: '__budget',
          label: locale === 'zh' ? 'CU 预算上限' : 'Max CU Budget',
          fieldType: 'number',
        },
      },
      ...dynamicNodes,
      {
        id: 'submit',
        type: 'ActionButton',
        props: {
          actionId: 'run_selected_template',
          label: locale === 'zh' ? '运行模板任务' : 'Launch Template Job',
          confirmLabel:
            locale === 'zh'
              ? `确认以 ${acc}（预估 ≤ ${estCu} CU）启动 ${tpl.name}？`
              : `Confirm launching ${tpl.name} on ${acc} (est. <= ${estCu} CU)?`,
          requiresConfirmation: true,
          variant: 'primary',
        },
      },
    ],
  });

  return proc.getSurface(`template_${tpl.name}`)!;
}

export const App: React.FC = () => {
  const qc = useQueryClient();
  const isFetchingAny = useIsFetching() > 0;
  const [nav, setNav] = useState<NavKey>('quickstart');
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [moreNavOpen, setMoreNavOpen] = useState(false);
  const [anchorPopoverOpen, setAnchorPopoverOpen] = useState(false);
  const [connModalOpen, setConnModalOpen] = useState(false);
  const [locale, setLocale] = useState<Locale>(() =>
    localStorage.getItem('colab_casa_locale') === 'en' ? 'en' : 'zh'
  );
  const [dark, setDark] = useState<boolean>(() =>
    localStorage.getItem('colab_casa_theme') === 'dark'
  );
  const [draftRestored, setDraftRestored] = useState<boolean>(() => {
    try {
      return Boolean(sessionStorage.getItem('colab_casa_qs_draft_v1'));
    } catch {
      return false;
    }
  });
  const [qsDraft, setQsDraft] = useState<QuickStartDraft>(() => {
    try {
      const raw = sessionStorage.getItem('colab_casa_qs_draft_v1');
      if (raw) {
        const parsed = JSON.parse(raw) as Partial<QuickStartDraft>;
        return {
          ...DEFAULT_QUICKSTART_DRAFT,
          ...parsed,
          step: parsed.step === 2 ? 2 : 1,
        };
      }
    } catch {
      // ignore corrupted sessionStorage
    }
    return DEFAULT_QUICKSTART_DRAFT;
  });
  const [opError, setOpError] = useState<{ title: string; detail: string } | null>(null);
  const [apiKey, setApiKey] = useState<string>(
    () => localStorage.getItem('colab_casa_api_key') ?? ''
  );
  const [rememberDevice, setRememberDevice] = useState<boolean>(() =>
    Boolean(localStorage.getItem('colab_casa_api_key'))
  );
  const [connectionState, setConnectionState] = useState<ConnectionState>(() =>
    localStorage.getItem('colab_casa_api_key') ? 'connecting' : 'disconnected'
  );
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [hasAdminScope, setHasAdminScope] = useState<boolean>(false);
  const [usageSnapshots, setUsageSnapshots] = useState<Record<string, UsageSnapshot>>({});
  const [lastCreatedColabAcc, setLastCreatedColabAcc] = useState<string | null>(null);
  const [copiedAccCmd, setCopiedAccCmd] = useState(false);
  const [toast, setToast] = useState<{ tone: 'ok' | 'danger'; msg: string } | null>(null);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [selectedTemplateName, setSelectedTemplateName] = useState<string>('embedding-batch');
  const [overviewData, setOverviewData] = useState<Record<string, unknown>>({});
  const [templateFormData, setTemplateFormData] = useState<Record<string, unknown>>({
    model_name: 'BAAI/bge-small-zh-v1.5',
    batch_size: 16,
    normalize: true,
    top_k: 10,
  });
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [newAccId, setNewAccId] = useState('');
  const [newAccLabel, setNewAccLabel] = useState('');
  const [newAccProvider, setNewAccProvider] = useState('colab');
  const [newAccApiKey, setNewAccApiKey] = useState('');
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
  const templatesTopRef = useRef<HTMLDivElement | null>(null);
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
    localStorage.setItem('colab_casa_theme', dark ? 'dark' : 'light');
  }, [dark]);

  useEffect(() => {
    localStorage.setItem('colab_casa_locale', locale);
  }, [locale]);

  const updateQsDraft = (patch: Partial<QuickStartDraft>) => {
    setDraftRestored(false);
    setQsDraft((prev) => {
      const next = { ...prev, ...patch };
      try {
        sessionStorage.setItem('colab_casa_qs_draft_v1', JSON.stringify(next));
      } catch {
        // ignore storage quota
      }
      return next;
    });
  };

  const resetQsDraft = () => {
    setDraftRestored(false);
    setQsDraft(DEFAULT_QUICKSTART_DRAFT);
    try {
      sessionStorage.removeItem('colab_casa_qs_draft_v1');
    } catch {
      // ignore
    }
  };

  const t = copy[locale];
  const client = useMemo(() => new ApiClient(apiKey), [apiKey]);
  const enabled = connectionState === 'connected' && Boolean(apiKey);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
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
      if (e.key === '?') {
        e.preventDefault();
        setShortcutsOpen((v) => !v);
      } else if (e.key === '/' && enabled) {
        e.preventDefault();
        setNav('jobs');
        window.requestAnimationFrame(() => jobSearchRef.current?.focus());
      } else if (e.key === 'r' && enabled && !connModalOpen && !selectedJobId && !shortcutsOpen) {
        e.preventDefault();
        void qc.invalidateQueries();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [selectedJobId, shortcutsOpen, enabled, connModalOpen, qc]);

  // Startup verification when a remembered API key exists in localStorage
  useEffect(() => {
    if (connectionState !== 'connecting' || !apiKey) return;
    let cancelled = false;
    void new ApiClient(apiKey)
      .probeConnection()
      .then((probe) => {
        if (cancelled) return;
        setHasAdminScope(probe.hasAdminScope);
        setConnectionError(null);
        setConnectionState('connected');
      })
      .catch((err) => {
        if (cancelled) return;
        if (err instanceof ApiError) {
          if (err.isNetworkError || err.status >= 500) {
            setConnectionState('network_error');
            setConnectionError(err.message);
          } else {
            setConnectionState('auth_error');
            setConnectionError(err.message);
            qc.clear();
          }
        } else {
          setConnectionState('network_error');
          setConnectionError(err instanceof Error ? err.message : String(err));
        }
      });
    return () => {
      cancelled = true;
    };
  }, [connectionState, apiKey, qc]);

  const presetsQ = useQuery({
    queryKey: ['model-presets', apiKey],
    queryFn: () => client.listModelPresets(),
    enabled,
  });
  const providersQ = useQuery({
    queryKey: ['providers', apiKey],
    queryFn: () => client.listProviders(),
    enabled,
  });
  const accountsQ = useQuery({
    queryKey: ['accounts', apiKey],
    queryFn: () => client.listAccounts(),
    enabled,
  });
  const templatesQ = useQuery({
    queryKey: ['templates', apiKey],
    queryFn: () => client.listTemplates(),
    enabled,
  });
  const jobsQ = useQuery({
    queryKey: ['jobs', apiKey],
    queryFn: () => client.listJobsPage({ limit: 50, offset: 0 }),
    enabled,
    refetchInterval: 4000,
    refetchIntervalInBackground: false,
  });
  const jobsPageQ = useQuery({
    queryKey: [
      'jobs-page',
      apiKey,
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
    queryKey: ['runtimes', apiKey],
    queryFn: () => client.listRuntimes(),
    enabled,
    refetchInterval: 4000,
    refetchIntervalInBackground: false,
  });
  const endpointsQ = useQuery({
    queryKey: ['endpoints', apiKey],
    queryFn: () => client.listEndpoints(),
    enabled,
    refetchInterval: 5000,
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
  const templatesPagination = useClientPagination(templates, 12, GRID_PAGE_SIZES);
  const runtimesPagination = useClientPagination(runtimes, 10, TABLE_PAGE_SIZES);
  const accountsPagination = useClientPagination(accounts, 10, TABLE_PAGE_SIZES);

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

  useEffect(() => {
    if (providers.length > 0 && !providers.some((p) => p.name === newAccProvider)) {
      setNewAccProvider(providers[0].name);
    }
  }, [providers, newAccProvider]);

  // Runtime 401 -> auth_error + clear cache; network/5xx -> network_error (keep key)
  useEffect(() => {
    if (!enabled) return;
    const errs = [
      providersQ.error,
      accountsQ.error,
      jobsQ.error,
      jobsPageQ.error,
      runtimesQ.error,
      templatesQ.error,
    ].filter(Boolean);
    for (const err of errs) {
      if (err instanceof ApiError) {
        if (err.status === 401) {
          setConnectionState('auth_error');
          setConnectionError(err.message);
          qc.clear();
          return;
        }
        if (err.isNetworkError || err.status >= 500) {
          setConnectionState('network_error');
          setConnectionError(err.message);
          return;
        }
      }
    }
  }, [
    enabled,
    providersQ.error,
    accountsQ.error,
    jobsQ.error,
    jobsPageQ.error,
    runtimesQ.error,
    templatesQ.error,
    qc,
  ]);

  const authError = connectionState === 'auth_error';
  const networkError = connectionState === 'network_error';
  const coreLoading =
    connectionState === 'connecting' ||
    (enabled &&
      (accountsQ.isLoading || providersQ.isLoading || jobsQ.isLoading || runtimesQ.isLoading));

  const notify = (tone: 'ok' | 'danger', msg: string) => {
    if (tone === 'danger') {
      setOpError({
        title: locale === 'zh' ? '操作未完成' : 'Action Failed',
        detail: msg,
      });
      return;
    }
    setToast({ tone, msg });
    window.setTimeout(() => setToast(null), 4500);
  };

  const refreshAll = async () => {
    if (connectionState === 'network_error' && apiKey) {
      setConnectionState('connecting');
      return;
    }
    await qc.invalidateQueries();
  };

  const handleVerifiedConnect = (
    key: string,
    remember: boolean,
    probe: ConnectionProbeResult
  ) => {
    setRememberDevice(remember);
    if (remember) {
      localStorage.setItem('colab_casa_api_key', key);
    } else {
      localStorage.removeItem('colab_casa_api_key');
    }
    setApiKey(key);
    setHasAdminScope(probe.hasAdminScope);
    setConnectionError(null);
    setConnectionState('connected');
    qc.setQueryData(['providers', key], probe.providers);
  };

  const handleDisconnect = () => {
    localStorage.removeItem('colab_casa_api_key');
    setApiKey('');
    setRememberDevice(false);
    setHasAdminScope(false);
    setConnectionError(null);
    setConnectionState('disconnected');
    setSelectedJobId(null);
    qc.clear();
  };

  const activeTemplate =
    templates.find((x) => x.name === selectedTemplateName) ?? templates[0] ?? null;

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
          locale === 'zh' ? '请先在「账号与凭证」页登记算力账号' : 'Create an account first'
        );
        return;
      }
      if (ev.actionId === 'quick_dispatch') {
        const tplName = String(ev.dataModel.templateName ?? 'gpu-smoke-test');
        const params: Record<string, unknown> =
          tplName === 'gpu-smoke-test' ? {} : { model_name: 'BAAI/bge-small-zh-v1.5' };
        const created = await client.runTemplate(tplName, {
          account_id: primaryAcc,
          idempotency_key: `ui-${Date.now()}`,
          accelerator: String(ev.dataModel.accelerator ?? 'CPU'),
          params,
          timeout_seconds: 180,
          max_cu_budget: Number(ev.dataModel.maxCu ?? 1.0),
        });
        notify('ok', `Job ${created.id.slice(0, 8)} queued`);
        setSelectedJobId(created.id);
        await refreshAll();
      } else if (ev.actionId === 'run_selected_template') {
        const tpl = activeTemplate;
        if (!tpl) return;
        const schemaKeys = Object.keys(tpl.parameters_schema.properties ?? {});
        const params: Record<string, unknown> = {};
        for (const k of schemaKeys) {
          if (ev.dataModel[k] !== undefined && ev.dataModel[k] !== '') {
            params[k] = ev.dataModel[k];
          }
        }
        const created = await client.runTemplate(tpl.name, {
          account_id: primaryAcc,
          idempotency_key: `tpl-${tpl.name}-${Date.now()}`,
          accelerator: String(ev.dataModel.__accelerator ?? 'T4'),
          params,
          timeout_seconds: Number(ev.dataModel.__timeout ?? tpl.default_timeout_seconds),
          max_cu_budget: Number(ev.dataModel.__budget ?? 2.0),
        });
        notify('ok', `Template job ${created.id.slice(0, 8)} queued`);
        setSelectedJobId(created.id);
        setNav('jobs');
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

  const templateSurface = useMemo(
    () =>
      activeTemplate
        ? buildTemplateA2UISurface(activeTemplate, locale, templateFormData)
        : null,
    [activeTemplate, locale, templateFormData]
  );

  const primaryNavItems: Array<{ key: NavKey; label: string; count?: number }> = [
    { key: 'quickstart', label: t.nav.quickstart },
    {
      key: 'endpoints',
      label: t.nav.endpoints,
      count: enabled && !authError ? endpoints.length : undefined,
    },
    {
      key: 'jobs',
      label: t.nav.jobs,
      count: enabled && !authError ? totalJobsCount : undefined,
    },
    {
      key: 'accounts',
      label: locale === 'zh' ? '账号' : 'Accounts',
      count: enabled && !authError ? accounts.length : undefined,
    },
  ];

  const secondaryNavItems: Array<{ key: NavKey; label: string; count?: number }> = [
    { key: 'overview', label: t.nav.overview },
    {
      key: 'templates',
      label: t.nav.templates,
      count: enabled && !authError ? templates.length : undefined,
    },
    {
      key: 'runtimes',
      label: t.nav.runtimes,
      count:
        enabled && !authError
          ? runtimes.filter((r) => r.state === 'active' || r.state === 'creating').length
          : undefined,
    },
    { key: 'integrations', label: t.nav.integrations },
  ];

  const isSecondaryNavActive = secondaryNavItems.some((item) => item.key === nav);
  const showMoreNav = moreNavOpen || isSecondaryNavActive;

  const knownBalanceAccounts = accounts.filter((a) => a.cu_balance !== null);
  const totalCuBalance = knownBalanceAccounts.reduce((sum, a) => sum + (a.cu_balance ?? 0), 0);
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
        {/* Bespoke Scale-to-Zero Aperture Brand Mark */}
        <button
          type="button"
          onClick={() => {
            setNav('quickstart');
            onSelect?.();
          }}
          className="mb-8 flex items-center gap-2.5 px-2.5 text-left cursor-pointer group"
        >
          <span className="relative flex h-6 w-6 shrink-0 items-center justify-center rounded-[7px] border border-hairline bg-surface shadow-xs transition-all duration-200 group-hover:border-brand/50 group-hover:scale-[1.03]">
            <svg viewBox="0 0 20 20" className="h-3.5 w-3.5" aria-hidden="true">
              <path
                d="M14.2 6.4A5.5 5.5 0 1 0 14.2 13.6"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.9"
                strokeLinecap="round"
                className="text-ink"
              />
              <circle
                cx="10"
                cy="10"
                r="2.1"
                className={
                  activeWorkloadCount > 0
                    ? 'fill-brand'
                    : enabled && !authError && !networkError
                      ? 'fill-ok'
                      : 'fill-brand'
                }
              />
            </svg>
          </span>
          <span className="text-[14px] font-semibold tracking-[-0.02em] text-ink">
            Colab<span className="text-muted font-normal">.casa</span>
          </span>
        </button>

        {/* Primary 4 Quiet Text Navigation Items + Collapsible More */}
        <nav className="space-y-0.5" aria-label="Main Navigation">
          {primaryNavItems.map((item) => {
            const active = nav === item.key;
            return (
              <button
                key={item.key}
                type="button"
                onClick={() => {
                  setNav(item.key);
                  setAnchorPopoverOpen(false);
                  onSelect?.();
                }}
                className={`relative flex w-full items-center justify-between rounded-lg px-3 py-2 text-[13px] transition-colors cursor-pointer ${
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
                  <span className="ml-2 font-mono text-[11px] text-muted tabular">
                    {item.count}
                  </span>
                )}
              </button>
            );
          })}

          <div className="pt-2">
            <button
              type="button"
              onClick={() => setMoreNavOpen((v) => !v)}
              aria-expanded={showMoreNav}
              className="flex w-full items-center justify-between rounded-lg px-3 py-2 text-[13px] text-muted hover:bg-subtle/70 hover:text-ink transition-colors cursor-pointer"
            >
              <span>{locale === 'zh' ? '更多' : 'More'}</span>
              <CaretDown
                className={`h-3.5 w-3.5 transition-transform ${showMoreNav ? 'rotate-180' : ''}`}
              />
            </button>

            {showMoreNav && (
              <div className="mt-0.5 space-y-0.5 pl-2">
                {secondaryNavItems.map((item) => {
                  const active = nav === item.key;
                  return (
                    <button
                      key={item.key}
                      type="button"
                      onClick={() => {
                        setNav(item.key);
                        setAnchorPopoverOpen(false);
                        onSelect?.();
                      }}
                      className={`relative flex w-full items-center justify-between rounded-lg px-3 py-1.5 text-[12.5px] transition-colors cursor-pointer ${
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
                        <span className="ml-2 font-mono text-[11px] text-muted tabular">
                          {item.count}
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        </nav>
      </div>

      {/* Bottom Calm CU & Idle Anchor (V03) */}
      <div className="relative pt-4">
        {anchorPopoverOpen && enabled && !authError && (
          <div className="absolute bottom-full left-0 right-0 mb-2 rounded-2xl border border-hairline bg-surface p-3.5 shadow-popover space-y-2.5 z-30 animate-popover-in">
            <div className="flex items-center justify-between text-[11px]">
              <span className="font-medium text-ink">
                {locale === 'zh' ? '已登记算力账号' : 'Compute Accounts'}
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
              <p className="text-[11px] text-muted">
                {locale === 'zh' ? '暂未登记账号' : 'No accounts registered'}
              </p>
            ) : (
              <div className="space-y-1.5 max-h-40 overflow-y-auto">
                {accounts.map((acc) => (
                  <div
                    key={acc.id}
                    className="flex items-center justify-between gap-2 rounded-lg bg-subtle/60 px-2.5 py-1.5 text-[11px]"
                  >
                    <span className="truncate font-medium text-ink" title={acc.label}>
                      {acc.id}
                    </span>
                    <span className="shrink-0 font-mono text-secondary tabular">
                      {acc.cu_balance !== null ? `${acc.cu_balance.toFixed(1)} CU` : '—'}
                    </span>
                  </div>
                ))}
              </div>
            )}
            <div className="flex items-center justify-between gap-1.5 border-t border-hairline pt-2 text-[11px]">
              <button
                type="button"
                onClick={() => {
                  setAnchorPopoverOpen(false);
                  setNav('accounts');
                  onSelect?.();
                }}
                className="text-brand hover:underline cursor-pointer"
              >
                {locale === 'zh' ? '管理账号' : 'Accounts'}
              </button>
              <button
                type="button"
                onClick={() => {
                  setAnchorPopoverOpen(false);
                  setConnModalOpen(true);
                }}
                className="text-muted hover:text-ink cursor-pointer"
              >
                {locale === 'zh' ? '连接设置' : 'Connection'}
              </button>
            </div>
          </div>
        )}

        <button
          type="button"
          onClick={() => {
            if (!enabled || authError || networkError) {
              setConnModalOpen(true);
            } else {
              setAnchorPopoverOpen((v) => !v);
            }
          }}
          data-testid="sidebar-cu-anchor"
          className="flex w-full items-center gap-2 rounded-full border border-hairline bg-surface px-3.5 py-2 text-left text-xs shadow-xs transition-all duration-150 hover:border-border-strong active:scale-[0.985] cursor-pointer"
        >
          <span className="relative flex h-2 w-2 shrink-0 items-center justify-center">
            {activeWorkloadCount > 0 && enabled && !authError && !networkError && (
              <span className="absolute inset-0 rounded-full bg-brand animate-status-halo" />
            )}
            <span
              className={`relative h-2 w-2 rounded-full ${
                !enabled
                  ? 'bg-brand'
                  : authError || networkError
                    ? 'bg-danger'
                    : activeWorkloadCount > 0
                      ? 'bg-brand'
                      : 'bg-ok'
              }`}
            />
          </span>
          <span className="truncate font-mono text-[11.5px] font-medium text-ink tabular">
            {!enabled
              ? connectionState === 'connecting'
                ? t.auth.connecting
                : t.auth.disconnected
              : authError
                ? t.auth.authError
                : networkError
                  ? t.auth.networkError
                  : knownBalanceAccounts.length > 0
                    ? `${totalCuBalance.toFixed(0)} CU · ${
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
                        ? '已连接 · 休眠'
                        : 'Connected · Idle'}
          </span>
        </button>

        <div className="mt-2 flex items-center justify-between px-2 text-[11px] text-muted">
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
            className="inline-flex items-center gap-0.5 rounded px-1 py-0.5 font-mono text-[10px] text-muted hover:bg-subtle hover:text-ink cursor-pointer"
            title={locale === 'zh' ? '键盘快捷键 (?)' : 'Keyboard Shortcuts (?)'}
          >
            <Keyboard className="h-3 w-3" />
            <span>?</span>
          </button>
        </div>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-zen-canvas text-ink flex">
      {/* Desktop Left Invisible Rail (V03 — 208px transparent rail with 1px hairline) */}
      <aside className="hidden lg:block w-[208px] shrink-0 border-r border-hairline bg-canvas/80 sticky top-0 h-screen">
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
          className={`sticky top-0 z-30 h-14 px-4 sm:px-8 flex items-center justify-between gap-3 bg-canvas/85 backdrop-blur-md ${
            nav === 'quickstart' ? '' : 'border-b border-hairline/70'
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
            {nav !== 'quickstart' && (
              <div className="min-w-0">
                <h1 className="truncate text-sm font-semibold tracking-tight text-ink">
                  {t.titles[nav]}
                </h1>
                <p className="hidden sm:block truncate text-[11px] text-muted">
                  {t.subtitles[nav]}
                </p>
              </div>
            )}
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            {/* Compact Connection Status Trigger -> Opens ConnectionModal */}
            <button
              type="button"
              onClick={() => setConnModalOpen(true)}
              className={`inline-flex h-8 items-center gap-1.5 rounded-full border px-2.5 text-xs font-medium transition-colors cursor-pointer ${
                connectionState === 'disconnected'
                  ? 'border-brand-border bg-brand-soft text-brand hover:bg-brand-soft/80'
                  : connectionState === 'connecting'
                    ? 'border-warn/35 bg-warn-soft text-warn'
                    : authError || networkError
                      ? 'border-danger/35 bg-danger-soft text-danger'
                      : 'border-hairline bg-surface text-secondary hover:border-border-strong hover:text-ink'
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  connectionState === 'disconnected'
                    ? 'bg-brand'
                    : connectionState === 'connecting'
                      ? 'bg-warn animate-pulse'
                      : authError || networkError
                        ? 'bg-danger'
                        : 'bg-ok'
                }`}
              />
              <span>
                {connectionState === 'disconnected'
                  ? t.auth.disconnected
                  : connectionState === 'connecting'
                    ? t.auth.connecting
                    : authError
                      ? t.auth.authError
                      : networkError
                        ? t.auth.networkError
                        : t.auth.connected}
              </span>
            </button>

            {enabled && (
              <button
                type="button"
                onClick={() => void refreshAll()}
                aria-label={t.actions.refresh}
                title={t.actions.refresh}
                className="flex h-8 w-8 items-center justify-center rounded-full border border-transparent text-muted hover:border-hairline hover:bg-surface hover:text-ink transition-colors cursor-pointer"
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
              className="h-8 rounded-full border border-transparent px-2.5 font-mono text-[11px] font-medium text-muted hover:border-hairline hover:bg-surface hover:text-ink transition-colors cursor-pointer"
            >
              {locale === 'zh' ? 'EN' : '中文'}
            </button>

            <button
              type="button"
              onClick={() => setDark((d) => !d)}
              aria-label="Toggle theme"
              className="flex h-8 w-8 items-center justify-center rounded-full border border-transparent text-muted hover:border-hairline hover:bg-surface hover:text-ink transition-colors cursor-pointer"
            >
              {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </header>

        {/* Main Workspace Canvas — Calm Centered Reading Width */}
        <main
          className={`flex-1 w-full mx-auto px-4 sm:px-8 pb-14 space-y-6 ${
            nav === 'quickstart' ? 'max-w-[1000px] pt-3' : 'max-w-[1120px] pt-6'
          }`}
        >
          {/* Toast Notification (aria-live polite) */}
          <div aria-live="polite" aria-atomic="true">
          {toast && (
            <div
              className={`flex items-center justify-between gap-3 rounded-lg border px-4 py-2.5 text-xs font-medium animate-panel ${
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
          {enabled && !authError && !networkError && (jobsQ.isError || runtimesQ.isError) && (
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

          {/* Auth / Network Error Notice */}
          {(authError || networkError) && (
            <ErrorNotice
              title={
                authError
                  ? locale === 'zh'
                    ? 'API Key 鉴权失败或已失效'
                    : 'API Key Authentication Failed'
                  : locale === 'zh'
                    ? '无法连接到控制平面服务'
                    : 'Control Plane Unreachable'
              }
              message={
                connectionError ??
                (locale === 'zh'
                  ? '请检查本地控制平面服务状态，或点击右侧按钮重新验证密钥。'
                  : 'Check the Control Plane server or re-verify your API key.')
              }
              action={
                <div className="flex items-center gap-2">
                  {networkError && (
                    <Button variant="secondary" size="sm" onClick={() => void refreshAll()}>
                      {locale === 'zh' ? '重试连接' : 'Retry'}
                    </Button>
                  )}
                  <Button variant="primary" size="sm" onClick={() => setConnModalOpen(true)}>
                    {t.auth.manage}
                  </Button>
                </div>
              }
            />
          )}

          {/* Disconnected / Connecting State -> 3-Step Cold-Start Guide */}
          {!enabled ? (
            <div className="space-y-5">
              <ResourceStrip
                locale={locale}
                connected={false}
                isLoading={connectionState === 'connecting'}
                isError={authError || networkError}
                accounts={[]}
                runtimes={[]}
                jobs={[]}
                providers={[]}
              />
              <Card className="p-6 space-y-5">
                <div className="flex flex-wrap items-start justify-between gap-4 border-b border-hairline pb-4">
                  <div className="space-y-1">
                    <div className="flex items-center gap-2">
                      <Plugs className="h-4 w-4 text-brand" weight="duotone" />
                      <h2 className="text-sm font-semibold text-ink">
                        {connectionState === 'connecting'
                          ? locale === 'zh'
                            ? '正在验证本地控制平面连接...'
                            : 'Verifying Control Plane connection...'
                          : t.empty.disconnectedTitle}
                      </h2>
                    </div>
                    <p className="text-xs text-muted leading-relaxed">
                      {locale === 'zh'
                        ? '本控制台直接连接同源 /api/v1 接口，按以下 3 步即可完成首次算力任务运行：'
                        : 'This console connects to same-origin /api/v1. Follow 3 steps to run your first compute job:'}
                    </p>
                  </div>
                  <Button
                    variant="primary"
                    disabled={connectionState === 'connecting'}
                    onClick={() => setConnModalOpen(true)}
                  >
                    <PlugsConnected className="h-3.5 w-3.5" />
                    {t.auth.connect}
                  </Button>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
                  <div className="rounded-md border border-hairline bg-canvas p-3.5 space-y-1.5">
                    <div className="font-mono text-[11px] font-semibold text-brand">01</div>
                    <div className="font-semibold text-ink">
                      {locale === 'zh' ? '连接本地控制平面' : 'Connect Control Plane'}
                    </div>
                    <p className="text-muted leading-relaxed">
                      {locale === 'zh'
                        ? '运行 colab-casa up 后复制终端打印的密钥（或读取数据目录 .bootstrap_api_key），点击「验证并连接」。'
                        : 'Run colab-casa up, copy the printed Admin Key (or .bootstrap_api_key), and verify.'}
                    </p>
                  </div>
                  <div className="rounded-md border border-hairline bg-canvas p-3.5 space-y-1.5">
                    <div className="font-mono text-[11px] font-semibold text-muted">02</div>
                    <div className="font-semibold text-ink">
                      {locale === 'zh' ? '登记并授权算力账号' : 'Register & Authorize Account'}
                    </div>
                    <p className="text-muted leading-relaxed">
                      {locale === 'zh'
                        ? '登记 Colab / SSH / RunPod 账号；真实 Colab 按提示在终端执行 colab-casa accounts auth 完成 OAuth。'
                        : 'Register Colab, SSH, or RunPod; real Colab completes OAuth via colab-casa accounts auth.'}
                    </p>
                  </div>
                  <div className="rounded-md border border-hairline bg-canvas p-3.5 space-y-1.5">
                    <div className="font-mono text-[11px] font-semibold text-muted">03</div>
                    <div className="font-semibold text-ink">
                      {locale === 'zh' ? '运行零输入基准示例' : 'Run Zero-Input Benchmark'}
                    </div>
                    <p className="text-muted leading-relaxed">
                      {locale === 'zh'
                        ? '在「快速开始」选择免输入的 Embedding 基准模板，完成显存体检与 A2UI 确认即可验证全链路。'
                        : 'Launch the zero-input Embedding Benchmark with VRAM preflight and A2UI confirmation.'}
                    </p>
                  </div>
                </div>
              </Card>
            </div>
          ) : (
            <>
              {/* QUICK START */}
              {nav === 'quickstart' && (
                <QuickStartView
                  client={client}
                  locale={locale}
                  connected={enabled}
                  hasAdminScope={hasAdminScope}
                  isLoading={coreLoading}
                  isError={authError || networkError}
                  draft={qsDraft}
                  draftRestored={draftRestored}
                  onDraftChange={updateQsDraft}
                  onResetDraft={resetQsDraft}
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

              {/* ENDPOINTS */}
              {nav === 'endpoints' && (
                <EndpointsView
                  client={client}
                  locale={locale}
                  hasAdminScope={hasAdminScope}
                  accounts={accounts}
                  endpoints={endpoints}
                  prefill={endpointPrefill}
                  onConsumePrefill={() => setEndpointPrefill(null)}
                  isLoading={endpointsQ.isLoading}
                  onNotify={notify}
                  onRefresh={refreshAll}
                />
              )}

              {/* INTEGRATIONS */}
              {nav === 'integrations' && (
                <IntegrationsView
                  client={client}
                  apiKey={apiKey}
                  locale={locale}
                  hasAdminScope={hasAdminScope}
                  endpoints={endpoints}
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
                    isError={authError}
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
                          <h2 className="text-xs font-semibold text-ink">
                            {locale === 'zh' ? '近期任务记录' : 'Recent Compute Ledger'}
                          </h2>
                          <span className="font-mono text-[11px] text-muted tabular">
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
                                      <span className="font-mono text-xs font-medium text-ink">
                                        {job.id.slice(0, 8)}
                                      </span>
                                      <span className="truncate text-xs font-medium text-secondary">
                                        {job.template_name ?? 'custom-script'}
                                      </span>
                                    </div>
                                    <div className="mt-0.5 font-mono text-[11px] text-muted tabular">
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

                      {/* Rate Reference */}
                      <Card className="px-4 py-3.5">
                        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline pb-2.5">
                          <h2 className="text-xs font-semibold text-ink">
                            {locale === 'zh'
                              ? 'Colab 加速器参考费率'
                              : 'Colab Accelerator Rate Reference'}
                          </h2>
                          <span className="font-mono text-[11px] text-muted">
                            {locale === 'zh' ? '实际扣费以 Google 实时计费为准' : 'Live metering by Google'}
                          </span>
                        </div>
                        <div className="mt-3 grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono text-xs tabular">
                          <div>
                            <div className="text-[11px] text-muted">CPU</div>
                            <div className="mt-0.5 font-medium text-ink">0.10 CU/hr</div>
                          </div>
                          <div>
                            <div className="text-[11px] text-muted">NVIDIA T4</div>
                            <div className="mt-0.5 font-medium text-ink">1.96 CU/hr</div>
                          </div>
                          <div>
                            <div className="text-[11px] text-muted">NVIDIA L4</div>
                            <div className="mt-0.5 font-medium text-ink">4.82 CU/hr</div>
                          </div>
                          <div>
                            <div className="text-[11px] text-muted">NVIDIA A100</div>
                            <div className="mt-0.5 font-medium text-ink">11.77 CU/hr</div>
                          </div>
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

              {/* TEMPLATES */}
              {nav === 'templates' && (
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start animate-panel">
                  <div ref={templatesTopRef} className="lg:col-span-5 space-y-2.5">
                    {templatesQ.isLoading ? (
                      <Card className="p-4 space-y-2.5">
                        <div className="h-16 rounded bg-subtle animate-pulse" />
                        <div className="h-16 rounded bg-subtle animate-pulse" />
                      </Card>
                    ) : templates.length === 0 ? (
                      <Card>
                        <EmptyState
                          compact
                          icon={<Cube className="h-4 w-4" />}
                          title={locale === 'zh' ? '无可用模板' : 'No Templates'}
                          description={t.empty.templates}
                        />
                      </Card>
                    ) : (
                      <>
                        {templatesPagination.pageItems.map((tpl) => {
                          const selected = activeTemplate?.name === tpl.name;
                          return (
                            <button
                              key={tpl.name}
                              type="button"
                              onClick={() => setSelectedTemplateName(tpl.name)}
                              className={`w-full text-left rounded-lg border p-4 transition-colors cursor-pointer ${
                                selected
                                  ? 'border-brand bg-brand-soft/45'
                                  : 'border-hairline bg-surface hover:border-border-strong hover:bg-subtle/40'
                              }`}
                            >
                              <div className="flex items-center justify-between gap-2">
                                <span className="font-mono text-xs font-semibold text-ink">
                                  {tpl.name}
                                </span>
                                <Badge tone={selected ? 'brand' : 'neutral'}>v{tpl.version}</Badge>
                              </div>
                              <p className="mt-1.5 text-xs text-muted leading-relaxed">
                                {tpl.description}
                              </p>
                              <div className="mt-2.5 flex flex-wrap gap-1.5">
                                {tpl.recommended_accelerators.map((acc) => (
                                  <span
                                    key={acc}
                                    className="rounded border border-hairline bg-canvas px-1.5 py-0.5 font-mono text-[10px] text-secondary"
                                  >
                                    {acc}
                                  </span>
                                ))}
                              </div>
                            </button>
                          );
                        })}
                        <Pagination
                          page={templatesPagination.page}
                          pageSize={templatesPagination.pageSize}
                          totalItems={templatesPagination.totalItems}
                          onPageChange={templatesPagination.setPage}
                          onPageSizeChange={templatesPagination.setPageSize}
                          pageSizeOptions={templatesPagination.pageSizeOptions}
                          locale={locale}
                          variant="standalone"
                          testId="pagination-templates"
                          scrollTargetRef={templatesTopRef}
                        />
                      </>
                    )}
                  </div>

                  <div className="lg:col-span-7">
                    {templateSurface ? (
                      <A2UISurface
                        key={templateSurface.surfaceId}
                        surface={templateSurface}
                        locale={locale}
                        onDataChange={(k, v) =>
                          setTemplateFormData((prev) => ({ ...prev, [k]: v }))
                        }
                        onAction={handleA2UIAction}
                        busyActionId={busyAction}
                      />
                    ) : (
                      <Card>
                        <EmptyState
                          compact
                          icon={<Cube className="h-4 w-4" />}
                          title={locale === 'zh' ? '选择左侧模板' : 'Select a Template'}
                          description={t.empty.templates}
                        />
                      </Card>
                    )}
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
                          onChange={(e) => setJobSearch(e.target.value)}
                          placeholder={
                            locale === 'zh'
                              ? '搜索 Job ID / 模板 / 账号（按 / 聚焦）'
                              : 'Search Job ID, template, account (press /)'
                          }
                          aria-label={locale === 'zh' ? '搜索计算任务' : 'Search jobs'}
                          className="h-9 w-full rounded-xl border border-hairline bg-canvas pl-8 pr-3 font-mono text-xs text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors"
                        />
                      </div>

                      <div className="relative">
                        <select
                          value={jobStatusFilter}
                          onChange={(e) => setJobStatusFilter(e.target.value)}
                          aria-label={locale === 'zh' ? '按状态筛选' : 'Filter by status'}
                          className="h-9 appearance-none rounded-xl border border-hairline bg-canvas pl-3 pr-7 text-xs text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors cursor-pointer"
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
                          className="h-9 appearance-none rounded-xl border border-hairline bg-canvas pl-3 pr-7 font-mono text-xs text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors cursor-pointer"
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
                          className="h-9 appearance-none rounded-xl border border-hairline bg-canvas pl-3 pr-7 font-mono text-xs text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors cursor-pointer"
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

                      <span className="ml-auto font-mono text-[11px] text-muted tabular">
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
                                  className="font-mono text-xs font-semibold text-brand hover:underline cursor-pointer"
                                >
                                  {job.id.slice(0, 8)} · {job.template_name ?? 'custom-script'}
                                </button>
                                <Badge tone={statusToTone(job.status)} mono={false}>
                                  {formatJobStatus(job.status, locale)}
                                </Badge>
                              </div>
                              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted font-mono tabular">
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
                          <table className="w-full text-left text-xs">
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
                                <span className="font-mono text-xs font-semibold text-ink truncate">
                                  {rt.provider_runtime_id ?? rt.attempt_token}
                                </span>
                                <Badge tone="neutral">{rt.accelerator}</Badge>
                              </div>
                              <div className="mt-1 font-mono text-[11px] text-muted">
                                account: {rt.account_id} · token: {rt.attempt_token}
                              </div>
                            </div>
                            <div className="flex items-center gap-2.5">
                              <Badge tone={statusToTone(rt.state)} mono={false}>
                                {formatRuntimeState(rt.state, locale)}
                              </Badge>
                              {rt.state !== 'stopped' && (
                                <Button
                                  variant="danger"
                                  size="sm"
                                  onClick={async () => {
                                    try {
                                      await client.stopRuntime(rt.id);
                                      notify('ok', `Stopped ${rt.attempt_token}`);
                                      await refreshAll();
                                    } catch (err) {
                                      notify('danger', String(err));
                                    }
                                  }}
                                >
                                  {t.actions.stop}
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
                <div className="space-y-5 animate-panel">
                  {providers.length > 0 && (
                    <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                      {providers.map((p) => (
                        <Card key={p.name} className="p-4 space-y-2.5">
                          <div className="flex items-center justify-between">
                            <span className="font-mono text-xs font-semibold uppercase tracking-wider text-ink">
                              {p.name}
                            </span>
                            <Badge tone="ok" mono={false}>
                              {p.supports_usage_query ? 'Metered' : 'Self-Hosted'}
                            </Badge>
                          </div>
                          <div className="flex flex-wrap gap-1.5">
                            {p.accelerators.map((accName) => (
                              <span
                                key={accName}
                                className="rounded border border-hairline bg-canvas px-1.5 py-0.5 font-mono text-[10px] text-muted"
                              >
                                {accName}
                              </span>
                            ))}
                          </div>
                        </Card>
                      ))}
                    </div>
                  )}

                  <Card className="p-4 space-y-3">
                    {!hasAdminScope ? (
                      <div className="flex flex-wrap items-center justify-between gap-3 text-xs text-secondary">
                        <span>
                          {locale === 'zh'
                            ? '当前连接的 API Key 缺少 admin 作用域，无法登记或解冻账号。请更换为 Admin Key（.bootstrap_api_key）。'
                            : 'Current API key lacks admin scope. Reconnect with an Admin Key (.bootstrap_api_key) to register or unfreeze accounts.'}
                        </span>
                        <Button
                          variant="secondary"
                          size="sm"
                          onClick={() => setConnModalOpen(true)}
                        >
                          {t.auth.manage}
                        </Button>
                      </div>
                    ) : (
                    <form
                      className="space-y-3"
                      onSubmit={async (e) => {
                        e.preventDefault();
                        if (!newAccId.trim() || !newAccLabel.trim()) return;
                        if (newAccProvider === 'runpod' && !newAccApiKey.trim()) {
                          notify(
                            'danger',
                            locale === 'zh'
                              ? 'RunPod 账号需要填写 API Key（将加密存入本地 Vault）'
                              : 'RunPod accounts require an API key (encrypted into local Vault)'
                          );
                          return;
                        }
                        try {
                          const creds =
                            newAccProvider === 'runpod'
                              ? { api_key: newAccApiKey.trim() }
                              : undefined;
                          const created = await client.createAccount(
                            newAccId.trim(),
                            newAccLabel.trim(),
                            newAccProvider,
                            creds
                          );
                          setNewAccId('');
                          setNewAccLabel('');
                          setNewAccApiKey('');
                          if (newAccProvider === 'colab') {
                            setLastCreatedColabAcc(created.id);
                          }
                          notify('ok', `Account record ${created.id} created (${newAccProvider})`);
                          await refreshAll();
                        } catch (err) {
                          notify('danger', err instanceof Error ? err.message : String(err));
                        }
                      }}
                    >
                      <div className="flex flex-col sm:flex-row gap-2.5">
                        <div className="relative">
                          <select
                            value={newAccProvider}
                            onChange={(e) => setNewAccProvider(e.target.value)}
                            aria-label="Compute Provider"
                            className="h-9 w-full sm:w-32 appearance-none rounded-xl border border-hairline bg-canvas pl-3 pr-8 font-mono text-xs text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors cursor-pointer"
                          >
                            {(providers.length > 0
                              ? providers.map((p) => p.name)
                              : ['colab', 'ssh', 'runpod']
                            ).map((name) => (
                              <option key={name} value={name}>
                                {name}
                              </option>
                            ))}
                          </select>
                          <CaretDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                        </div>
                        <input
                          value={newAccId}
                          onChange={(e) => setNewAccId(e.target.value)}
                          placeholder="Account ID (e.g. my-colab)"
                          className="h-9 w-full sm:w-56 rounded-xl border border-hairline bg-canvas px-3 font-mono text-xs text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors"
                        />
                        <input
                          value={newAccLabel}
                          onChange={(e) => setNewAccLabel(e.target.value)}
                          placeholder="Label (e.g. My Colab Account / Local GPU)"
                          className="h-9 flex-1 rounded-xl border border-hairline bg-canvas px-3 text-xs text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors"
                        />
                        <Button type="submit" variant="primary">
                          <Plus className="h-3.5 w-3.5" />
                          {locale === 'zh' ? '登记账号' : 'Register'}
                        </Button>
                      </div>

                      {newAccProvider === 'runpod' && (
                        <input
                          type="password"
                          value={newAccApiKey}
                          onChange={(e) => setNewAccApiKey(e.target.value)}
                          placeholder={
                            locale === 'zh'
                              ? 'RunPod API Key（rpa_...，加密写入 AES-256-GCM Vault，不入库）'
                              : 'RunPod API Key (rpa_..., encrypted into AES-256-GCM Vault)'
                          }
                          className="h-8 w-full rounded-md border border-hairline bg-canvas px-2.5 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                        />
                      )}

                      {newAccProvider === 'ssh' && (
                        <p className="font-mono text-[11px] text-muted">
                          {locale === 'zh'
                            ? '提示：为避免私钥经过浏览器，SSH 私钥与 known_hosts 请使用 CLI：colab-casa accounts create <id> <label> --provider ssh --credentials-file ssh.json'
                            : 'Tip: Register SSH credentials via CLI: colab-casa accounts create <id> <label> --provider ssh --credentials-file ssh.json'}
                        </p>
                      )}
                    </form>
                    )}

                    {lastCreatedColabAcc && (
                      <div className="rounded-md border border-hairline bg-canvas p-3 space-y-2 text-xs">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-medium text-ink">
                            {locale === 'zh'
                              ? `账号记录 ${lastCreatedColabAcc} 已创建 · 真实 Colab 需完成 OAuth 授权`
                              : `Account record ${lastCreatedColabAcc} created · Complete OAuth for real Colab`}
                          </span>
                          <button
                            type="button"
                            onClick={() => setLastCreatedColabAcc(null)}
                            className="text-muted hover:text-ink cursor-pointer"
                          >
                            <X className="h-3.5 w-3.5" />
                          </button>
                        </div>
                        <div className="flex items-center gap-2">
                          <code className="flex-1 truncate rounded border border-hairline bg-surface px-2.5 py-1.5 font-mono text-[11px] text-ink">
                            colab-casa accounts auth {lastCreatedColabAcc}
                          </code>
                          <Button
                            variant="secondary"
                            size="sm"
                            onClick={() => {
                              void navigator.clipboard?.writeText(
                                `colab-casa accounts auth ${lastCreatedColabAcc}`
                              );
                              setCopiedAccCmd(true);
                              window.setTimeout(() => setCopiedAccCmd(false), 2000);
                            }}
                          >
                            <Copy className="h-3.5 w-3.5" />
                            {copiedAccCmd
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
                  </Card>

                  <Card className="overflow-hidden">
                    {accounts.length === 0 ? (
                      <EmptyState
                        compact
                        icon={<Key className="h-4 w-4" />}
                        title={locale === 'zh' ? '暂无已登记账号' : 'No Accounts Registered'}
                        description={t.empty.accounts}
                      />
                    ) : (
                      <>
                        <div className="divide-y divide-hairline">
                          {accountsPagination.pageItems.map((acc) => (
                            <div
                              key={acc.id}
                              className="px-4 py-3.5 flex flex-wrap items-center justify-between gap-4"
                            >
                              <div className="min-w-0">
                                <div className="flex items-center gap-2">
                                  <span className="font-mono text-xs font-semibold text-ink">
                                    {acc.id}
                                  </span>
                                  <Badge tone="neutral">{acc.provider}</Badge>
                                  <span className="truncate text-xs text-secondary">
                                    {acc.label}
                                  </span>
                                </div>
                                <div className="mt-1 flex flex-wrap items-center gap-2 font-mono text-[11px] text-muted tabular">
                                  <span>
                                    {locale === 'zh' ? '可用余额：' : 'Balance: '}
                                    {acc.cu_balance !== null
                                      ? `${acc.cu_balance.toFixed(2)} CU`
                                      : t.metrics.unavailable}
                                  </span>
                                  {usageSnapshots[acc.id] && (() => {
                                    const snap = usageSnapshots[acc.id];
                                    const ageSec = Math.max(
                                      0,
                                      Math.floor(Date.now() / 1000 - snap.sampled_at)
                                    );
                                    const stale = ageSec > 900;
                                    return (
                                      <>
                                        <span>
                                          ·{' '}
                                          {new Date(snap.sampled_at * 1000).toLocaleTimeString()}
                                        </span>
                                        {snap.usage_rate_per_hr !== null && (
                                          <span>· {snap.usage_rate_per_hr.toFixed(2)} CU/hr</span>
                                        )}
                                        {stale && (
                                          <Badge tone="warn" mono={false}>
                                            {locale === 'zh' ? '余额已陈旧' : 'Stale'}
                                          </Badge>
                                        )}
                                      </>
                                    );
                                  })()}
                                </div>
                              </div>
                              <div className="flex items-center gap-2">
                                <Badge tone={statusToTone(acc.status)} mono={false}>
                                  {formatAccountStatus(acc.status, locale)}
                                </Badge>
                                <Button
                                  variant="secondary"
                                  size="sm"
                                  onClick={async () => {
                                    try {
                                      const res = await client.syncUsage(acc.id);
                                      setUsageSnapshots((prev) => ({ ...prev, [acc.id]: res }));
                                      notify('ok', `Balance synced: ${res.cu_balance} CU`);
                                      await refreshAll();
                                    } catch (err) {
                                      notify(
                                        'danger',
                                        err instanceof Error ? err.message : String(err)
                                      );
                                    }
                                  }}
                                >
                                  {t.actions.syncUsage}
                                </Button>
                                {acc.status === 'frozen' && hasAdminScope && (
                                  <Button
                                    variant="primary"
                                    size="sm"
                                    onClick={async () => {
                                      try {
                                        await client.unfreezeAccount(acc.id);
                                        notify('ok', `Account ${acc.id} unfrozen`);
                                        await refreshAll();
                                      } catch (err) {
                                        notify(
                                          'danger',
                                          err instanceof Error ? err.message : String(err)
                                        );
                                      }
                                    }}
                                  >
                                    <ShieldCheck className="h-3.5 w-3.5" />
                                    {t.actions.unfreeze}
                                  </Button>
                                )}
                              </div>
                            </div>
                          ))}
                        </div>
                        <Pagination
                          page={accountsPagination.page}
                          pageSize={accountsPagination.pageSize}
                          totalItems={accountsPagination.totalItems}
                          onPageChange={accountsPagination.setPage}
                          onPageSizeChange={accountsPagination.setPageSize}
                          pageSizeOptions={accountsPagination.pageSizeOptions}
                          locale={locale}
                          variant="footer"
                          testId="pagination-accounts"
                        />
                      </>
                    )}
                  </Card>
                </div>
              )}
            </>
          )}
        </main>
      </div>

      {/* Standalone Control Plane Connection Modal */}
      <ConnectionModal
        open={connModalOpen}
        onClose={() => setConnModalOpen(false)}
        locale={locale}
        connectionState={connectionState}
        hasAdminScope={hasAdminScope}
        initialKey={apiKey}
        initialRemember={rememberDevice}
        onVerifiedConnect={handleVerifiedConnect}
        onDisconnect={handleDisconnect}
      />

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
                <h2 id="shortcuts-modal-title" className="text-sm font-semibold text-ink">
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
            <div className="p-5 space-y-2.5 text-xs">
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
                  <kbd className="rounded border border-hairline bg-subtle px-2 py-0.5 font-mono text-[11px] font-semibold text-ink">
                    {item.key}
                  </kbd>
                </div>
              ))}
              <p className="pt-1 text-[11px] text-muted">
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
        apiKey={apiKey}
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

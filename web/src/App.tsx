import { useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Activity,
  Cpu,
  Download,
  KeyRound,
  Layers,
  Moon,
  RefreshCw,
  Server,
  ShieldCheck,
  Sparkles,
  Sun,
  Terminal,
  X,
} from 'lucide-react';
import React, { useEffect, useMemo, useState } from 'react';
import { A2UISurface } from './components/A2UISurface';
import { SimpleWizard } from './components/SimpleWizard';
import {
  type A2UIActionEvent,
  type A2UIComponentNode,
  A2UIMessageProcessor,
  type A2UISurfaceState,
} from './lib/a2ui';
import {
  ApiClient,
  type ArtifactRecord,
  type JobRecord,
  type TemplateInfo,
} from './lib/api';
import { copy, type Locale } from './lib/i18n';

type NavKey = 'overview' | 'templates' | 'jobs' | 'runtimes' | 'accounts';

function statusBadgeClass(status: string): string {
  switch (status) {
    case 'succeeded':
    case 'active':
    case 'released':
      return 'bg-ok/10 text-ok border-ok/25';
    case 'running':
    case 'provisioning':
    case 'uploading':
    case 'downloading':
    case 'queued':
      return 'bg-warn/10 text-warn border-warn/25';
    case 'failed':
    case 'frozen':
    case 'cleanup_unknown':
    case 'interrupted':
      return 'bg-danger/10 text-danger border-danger/25';
    default:
      return 'bg-subtle text-muted border-hairline';
  }
}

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
            text: locale === 'zh' ? 'Agent 异常诊断面' : 'Agent Diagnostic Surface',
          },
        },
        {
          id: 'badge',
          type: 'Badge',
          props: { label: 'A2UI v1.0', tone: 'signal' },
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
          props: { label: 'Trusted Catalog', tone: 'signal' },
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
                ? '确认按此预算申请 Colab Runtime？'
                : 'Confirm provisioning Colab Runtime under this budget?',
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
            { label: locale === 'zh' ? '预估最大消耗' : 'Est. Max CU', value: '$.__estCu', unit: 'CU' },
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
  const [nav, setNav] = useState<NavKey>('overview');
  const [uiMode, setUiMode] = useState<'simple' | 'expert'>(() =>
    localStorage.getItem('colab_casa_ui_mode') === 'expert' ? 'expert' : 'simple'
  );
  const [locale, setLocale] = useState<Locale>('zh');
  const [dark, setDark] = useState(false);
  const [apiKey, setApiKey] = useState<string>(
    () => localStorage.getItem('colab_casa_api_key') ?? ''
  );
  const [rememberDevice, setRememberDevice] = useState<boolean>(() =>
    Boolean(localStorage.getItem('colab_casa_api_key'))
  );
  const [keyInput, setKeyInput] = useState(apiKey);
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

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark);
  }, [dark]);

  useEffect(() => {
    if (!selectedJobId) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setSelectedJobId(null);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [selectedJobId]);

  const t = copy[locale];
  const client = useMemo(() => new ApiClient(apiKey), [apiKey]);
  const enabled = Boolean(apiKey);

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
    queryFn: () => client.listJobs(),
    enabled,
    refetchInterval: 4000,
  });
  const runtimesQ = useQuery({
    queryKey: ['runtimes', apiKey],
    queryFn: () => client.listRuntimes(),
    enabled,
    refetchInterval: 4000,
  });

  const selectedJob = useMemo(
    () => (jobsQ.data ?? []).find((j) => j.id === selectedJobId) ?? null,
    [jobsQ.data, selectedJobId]
  );

  const jobLogsQ = useQuery({
    queryKey: ['job-logs', selectedJobId, apiKey],
    queryFn: () => client.getJobLogs(selectedJobId!),
    enabled: Boolean(enabled && selectedJobId),
    refetchInterval: 2000,
  });

  const jobArtifactsQ = useQuery({
    queryKey: ['job-artifacts', selectedJobId, apiKey],
    queryFn: () => client.listJobArtifacts(selectedJobId!),
    enabled: Boolean(enabled && selectedJobId),
  });

  const presets = presetsQ.data ?? [];
  const providers = providersQ.data ?? [];

  useEffect(() => {
    if (providers.length > 0 && !providers.some((p) => p.name === newAccProvider)) {
      setNewAccProvider(providers[0].name);
    }
  }, [providers, newAccProvider]);
  const accounts = accountsQ.data ?? [];
  const templates = templatesQ.data ?? [];
  const jobs = jobsQ.data ?? [];
  const runtimes = runtimesQ.data ?? [];

  const totalBalance = accounts.reduce((acc, a) => acc + (a.cu_balance ?? 0), 0);
  const activeRuntimes = runtimes.filter(
    (r) => r.state === 'active' || r.state === 'creating'
  ).length;
  const succeededJobs = jobs.filter((j) => j.status === 'succeeded').length;
  const frozenCount = accounts.filter((a) => a.status === 'frozen').length;

  const notify = (tone: 'ok' | 'danger', msg: string) => {
    setToast({ tone, msg });
    window.setTimeout(() => setToast(null), 4500);
  };

  const refreshAll = async () => {
    await qc.invalidateQueries();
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
        notify('danger', locale === 'zh' ? '请先在账号页登记一个账号' : 'Create an account first');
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

  const activeTemplate =
    templates.find((x) => x.name === selectedTemplateName) ?? templates[0] ?? null;

  const templateSurface = useMemo(
    () =>
      activeTemplate
        ? buildTemplateA2UISurface(activeTemplate, locale, templateFormData)
        : null,
    [activeTemplate, locale, templateFormData]
  );

  const navItems: Array<{ key: NavKey; label: string; icon: React.ElementType }> = [
    { key: 'overview', label: t.nav.overview, icon: Activity },
    { key: 'templates', label: t.nav.templates, icon: Sparkles },
    { key: 'jobs', label: t.nav.jobs, icon: Layers },
    { key: 'runtimes', label: t.nav.runtimes, icon: Cpu },
    { key: 'accounts', label: t.nav.accounts, icon: Server },
  ];

  return (
    <div className="min-h-screen bg-canvas text-ink flex flex-col lg:flex-row">
      {/* Architectural Left Rail (Desktop) / Compact Studio Top Bar (Mobile) */}
      <aside className="w-full lg:w-60 shrink-0 border-b lg:border-b-0 lg:border-r border-hairline bg-surface/80 flex flex-col justify-between">
        <div>
          <div className="px-5 py-4 lg:px-6 lg:py-6 flex items-center justify-between border-b border-hairline">
            <div className="flex items-baseline gap-2">
              <span className="font-display text-2xl tracking-[-0.02em] text-ink">
                Colab<span className="text-signal">.casa</span>
              </span>
              <span className="font-mono text-[10px] text-muted">v0.1</span>
            </div>
            {/* Compact mobile controls */}
            <div className="flex lg:hidden items-center gap-2">
              {enabled && (
                <span
                  title={t.auth.connected}
                  className="h-2 w-2 rounded-full bg-ok"
                />
              )}
              <button
                type="button"
                onClick={() => setLocale(locale === 'zh' ? 'en' : 'zh')}
                className="rounded-lg border border-hairline px-2 py-1 font-mono text-[11px] text-muted"
              >
                {locale === 'zh' ? 'EN' : '中文'}
              </button>
              <button
                type="button"
                onClick={() => setDark((d) => !d)}
                aria-label="Toggle theme mobile"
                className="rounded-lg border border-hairline p-1.5 text-muted"
              >
                {dark ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
              </button>
            </div>
          </div>

          <nav className="px-3 py-2 lg:p-3 flex lg:flex-col gap-1 overflow-x-auto">
            {navItems.map((item) => {
              const Icon = item.icon;
              const active = nav === item.key;
              return (
                <button
                  key={item.key}
                  type="button"
                  onClick={() => {
                    setNav(item.key);
                    setUiMode('expert');
                    localStorage.setItem('colab_casa_ui_mode', 'expert');
                  }}
                  className={`flex items-center gap-2.5 lg:gap-3 rounded-xl px-3 py-2 lg:px-3.5 lg:py-2.5 text-xs lg:text-sm font-medium whitespace-nowrap transition-colors ${
                    uiMode === 'expert' && active
                      ? 'bg-signal-soft text-signal'
                      : 'text-muted hover:bg-subtle hover:text-ink'
                  }`}
                >
                  <Icon className="h-4 w-4 shrink-0" strokeWidth={1.75} />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>
        </div>

        <div className="hidden lg:block p-4 border-t border-hairline space-y-3">
          <div className="flex items-center justify-between gap-2">
            <button
              type="button"
              onClick={() => setLocale(locale === 'zh' ? 'en' : 'zh')}
              className="rounded-lg border border-hairline px-2.5 py-1 font-mono text-[11px] text-muted hover:text-ink transition-colors"
            >
              {locale === 'zh' ? 'EN' : '中文'}
            </button>
            <button
              type="button"
              onClick={() => setDark((d) => !d)}
              aria-label="Toggle theme"
              className="rounded-lg border border-hairline p-1.5 text-muted hover:text-ink transition-colors"
            >
              {dark ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
            </button>
          </div>
          {enabled && (
            <div className="flex items-center justify-between text-xs">
              <span
                className={`inline-flex items-center gap-1.5 font-medium ${
                  accountsQ.isError ? 'text-danger' : 'text-ok'
                }`}
              >
                <span
                  className={`h-2 w-2 rounded-full ${
                    accountsQ.isError ? 'bg-danger' : 'bg-ok'
                  }`}
                />
                {accountsQ.isError
                  ? locale === 'zh'
                    ? '鉴权失败'
                    : 'Auth Error'
                  : t.auth.connected}
              </span>
              <button
                type="button"
                onClick={() => {
                  localStorage.removeItem('colab_casa_api_key');
                  setApiKey('');
                  setKeyInput('');
                }}
                className="text-muted hover:text-danger transition-colors"
              >
                {t.auth.disconnect}
              </button>
            </div>
          )}
        </div>
      </aside>

      {/* Main Studio Canvas */}
      <main className="flex-1 min-w-0 px-6 py-8 lg:px-12 lg:py-10 max-w-[1440px]">
        {/* Connection Bar if not authenticated */}
        {!enabled && (
          <div className="mb-8 rounded-2xl border border-hairline bg-surface p-6 max-w-2xl animate-surface">
            <div className="flex items-center gap-2.5 mb-3">
              <KeyRound className="h-4 w-4 text-signal" />
              <h2 className="font-display text-2xl tracking-[-0.02em]">
                {locale === 'zh' ? '连接自托管控制平面' : 'Connect Control Plane'}
              </h2>
            </div>
            <p className="text-sm text-muted mb-4 leading-relaxed">
              {locale === 'zh'
                ? '使用 Bootstrap 或已签发的 Bearer API Key 建立会话，所有算力操作均通过本地 Control Plane 执行。'
                : 'Authenticate with your Bearer API Key. All compute requests flow strictly through the Control Plane.'}
            </p>
            <form
              className="space-y-2.5"
              onSubmit={(e) => {
                e.preventDefault();
                const trimmed = keyInput.trim();
                if (!trimmed) return;
                if (rememberDevice) {
                  localStorage.setItem('colab_casa_api_key', trimmed);
                } else {
                  localStorage.removeItem('colab_casa_api_key');
                }
                setApiKey(trimmed);
              }}
            >
              <div className="flex flex-col sm:flex-row gap-2.5">
                <input
                  type="password"
                  value={keyInput}
                  onChange={(e) => setKeyInput(e.target.value)}
                  placeholder={t.auth.placeholder}
                  className="flex-1 rounded-xl border border-hairline bg-canvas px-3.5 py-2.5 font-mono text-xs text-ink"
                />
                <button
                  type="submit"
                  className="rounded-xl bg-signal px-5 py-2.5 text-xs font-semibold text-white hover:opacity-95"
                >
                  {t.auth.connect}
                </button>
              </div>
              <label className="inline-flex items-center gap-2 text-xs text-muted cursor-pointer">
                <input
                  type="checkbox"
                  checked={rememberDevice}
                  onChange={(e) => setRememberDevice(e.target.checked)}
                  className="rounded border-hairline accent-signal"
                />
                {locale === 'zh'
                  ? '在此设备记住 API Key（不勾选则仅保留在当前内存会话）'
                  : 'Remember API key on this device (unchecked = memory-only session)'}
              </label>
            </form>
          </div>
        )}

        {/* Toast Notification */}
        {toast && (
          <div
            className={`mb-6 flex items-center justify-between rounded-xl border px-4 py-3 text-xs font-medium ${
              toast.tone === 'ok'
                ? 'border-ok/30 bg-ok/10 text-ok'
                : 'border-danger/30 bg-danger/10 text-danger'
            }`}
          >
            <span>{toast.msg}</span>
            <button type="button" onClick={() => setToast(null)}>
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}

        {/* Top Page Header (No kickers/eyebrows — heading carries its own weight) */}
        <header className="mb-8 flex flex-wrap items-end justify-between gap-4 border-b border-hairline pb-5">
          <h1 className="font-display text-4xl lg:text-[42px] tracking-[-0.025em] leading-none text-ink">
            {uiMode === 'simple'
              ? locale === 'zh'
                ? '小白向导'
                : 'Guided Wizard'
              : t.titles[nav]}
          </h1>
          <div className="flex items-center gap-2.5">
            <div className="inline-flex rounded-xl border border-hairline bg-surface p-0.5 text-xs">
              <button
                type="button"
                onClick={() => {
                  setUiMode('simple');
                  localStorage.setItem('colab_casa_ui_mode', 'simple');
                }}
                className={`rounded-lg px-3 py-1.5 font-medium transition ${
                  uiMode === 'simple'
                    ? 'bg-signal text-white'
                    : 'text-muted hover:text-ink'
                }`}
              >
                {locale === 'zh' ? '小白向导' : 'Simple'}
              </button>
              <button
                type="button"
                onClick={() => {
                  setUiMode('expert');
                  localStorage.setItem('colab_casa_ui_mode', 'expert');
                }}
                className={`rounded-lg px-3 py-1.5 font-medium transition ${
                  uiMode === 'expert'
                    ? 'bg-signal text-white'
                    : 'text-muted hover:text-ink'
                }`}
              >
                {locale === 'zh' ? '专业模式' : 'Expert'}
              </button>
            </div>
            {enabled && (
              <button
                type="button"
                onClick={() => void refreshAll()}
              className="inline-flex items-center gap-1.5 rounded-xl border border-hairline bg-surface px-3.5 py-2 text-xs font-medium text-muted hover:text-ink transition-colors"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              {t.actions.refresh}
            </button>
          )}
          </div>
        </header>

        {uiMode === 'simple' ? (
          <SimpleWizard
            client={client}
            locale={locale}
            accounts={accounts}
            presets={presets}
            recentJobs={jobs}
            onNotify={notify}
            onRefresh={refreshAll}
            onInspectJob={(jid) => setSelectedJobId(jid)}
          />
        ) : (
        <>
        {/* OVERVIEW */}
        {nav === 'overview' && (
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-8 items-start">
            <div className="xl:col-span-7 space-y-8">
              {/* Architectural Horizontal Compute Ledger (Pixel-perfect 1px hairlines across all breakpoints) */}
              <section className="grid grid-cols-2 sm:grid-cols-4 gap-px bg-hairline overflow-hidden rounded-2xl border border-hairline">
                <div className="bg-surface p-5">
                  <div className="text-xs text-muted">{t.metrics.balance}</div>
                  <div className="mt-2 font-mono text-2xl font-medium text-ink tabular">
                    {totalBalance.toFixed(1)}
                    <span className="ml-1 text-xs font-normal text-muted">CU</span>
                  </div>
                </div>
                <div className="bg-surface p-5">
                  <div className="text-xs text-muted">{t.metrics.activeRuntimes}</div>
                  <div className="mt-2 font-mono text-2xl font-medium text-ink tabular">
                    {activeRuntimes}
                  </div>
                </div>
                <div className="bg-surface p-5">
                  <div className="text-xs text-muted">{t.metrics.succeededJobs}</div>
                  <div className="mt-2 font-mono text-2xl font-medium text-ink tabular">
                    {succeededJobs}
                  </div>
                </div>
                <div className="bg-surface p-5">
                  <div className="text-xs text-muted">{t.metrics.guardrail}</div>
                  <div className="mt-2 flex items-center gap-1.5 text-sm font-semibold">
                    <ShieldCheck
                      className={`h-4 w-4 ${frozenCount > 0 ? 'text-danger' : 'text-ok'}`}
                    />
                    <span className={frozenCount > 0 ? 'text-danger' : 'text-ok'}>
                      {frozenCount > 0
                        ? `${frozenCount} Frozen`
                        : locale === 'zh'
                          ? '正常'
                          : 'Armed'}
                    </span>
                  </div>
                </div>
              </section>

              {/* Recent Jobs Table */}
              <section className="rounded-2xl border border-hairline bg-surface overflow-hidden">
                <div className="flex items-center justify-between px-5 py-4 border-b border-hairline">
                  <h2 className="text-sm font-semibold text-ink">
                    {locale === 'zh' ? '近期任务记录' : 'Recent Compute Ledger'}
                  </h2>
                  <span className="font-mono text-xs text-muted tabular">
                    {jobs.length} total
                  </span>
                </div>
                {jobs.length === 0 ? (
                  <p className="p-6 text-sm text-muted">{t.empty.jobs}</p>
                ) : (
                  <div className="divide-y divide-hairline">
                    {jobs.slice(0, 8).map((job) => (
                      <button
                        key={job.id}
                        type="button"
                        onClick={() => setSelectedJobId(job.id)}
                        className="w-full px-5 py-3.5 flex items-center justify-between gap-4 text-left hover:bg-canvas/70 transition-colors"
                      >
                        <div className="min-w-0">
                          <div className="flex items-center gap-2.5">
                            <span className="font-mono text-xs font-medium text-ink">
                              {job.id.slice(0, 8)}
                            </span>
                            <span className="truncate text-sm font-medium text-ink">
                              {job.template_name ?? 'custom-script'}
                            </span>
                          </div>
                          <div className="mt-0.5 font-mono text-[11px] text-muted tabular">
                            {String(job.payload.accelerator ?? 'CPU')} · est.{' '}
                            {job.estimated_cu.toFixed(3)} CU · cleanup:{' '}
                            {job.runtime_cleanup_state}
                          </div>
                        </div>
                        <span
                          className={`shrink-0 rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-medium ${statusBadgeClass(
                            job.status
                          )}`}
                        >
                          {job.status}
                        </span>
                      </button>
                    ))}
                  </div>
                )}
              </section>

              {/* System Telemetry & Accelerator Rate Reference */}
              <section className="rounded-2xl border border-hairline bg-surface/70 px-5 py-4">
                <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-hairline">
                  <h2 className="text-xs font-semibold text-ink">
                    {locale === 'zh' ? '控制平面运行规格与参考费率' : 'Control Plane & Rate Reference'}
                  </h2>
                  <span className="font-mono text-[11px] text-muted">
                    TLS 1.3 · X25519MLKEM768 · SQLite WAL
                  </span>
                </div>
                <div className="mt-3 grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono text-xs tabular">
                  <div>
                    <div className="text-[11px] text-muted">CPU</div>
                    <div className="mt-0.5 text-ink">0.10 CU/hr</div>
                  </div>
                  <div>
                    <div className="text-[11px] text-muted">NVIDIA T4</div>
                    <div className="mt-0.5 text-ink">1.96 CU/hr</div>
                  </div>
                  <div>
                    <div className="text-[11px] text-muted">NVIDIA L4</div>
                    <div className="mt-0.5 text-ink">4.82 CU/hr</div>
                  </div>
                  <div>
                    <div className="text-[11px] text-muted">NVIDIA A100</div>
                    <div className="mt-0.5 text-ink">11.77 CU/hr</div>
                  </div>
                </div>
              </section>
            </div>

            {/* Right Column: Live A2UI Dynamic Surface */}
            <div className="xl:col-span-5">
              <A2UISurface
                surface={overviewSurface}
                onDataChange={(k, v) =>
                  setOverviewData((prev) => ({ ...prev, [k]: v }))
                }
                onAction={handleA2UIAction}
                busyActionId={busyAction}
              />
            </div>
          </div>
        )}

        {/* TEMPLATES */}
        {nav === 'templates' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
            <div className="lg:col-span-5 space-y-3">
              {templates.map((tpl) => {
                const selected = activeTemplate?.name === tpl.name;
                return (
                  <button
                    key={tpl.name}
                    type="button"
                    onClick={() => setSelectedTemplateName(tpl.name)}
                    className={`w-full text-left rounded-2xl border p-5 transition-all ${
                      selected
                        ? 'border-signal bg-surface'
                        : 'border-hairline bg-surface/60 hover:bg-surface'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-sm font-semibold text-ink">
                        {tpl.name}
                      </span>
                      <span className="font-mono text-[11px] text-muted">
                        v{tpl.version}
                      </span>
                    </div>
                    <p className="mt-2 text-xs text-muted leading-relaxed">
                      {tpl.description}
                    </p>
                    <div className="mt-3 flex flex-wrap gap-1.5">
                      {tpl.recommended_accelerators.map((acc) => (
                        <span
                          key={acc}
                          className="rounded-md bg-subtle px-2 py-0.5 font-mono text-[11px] text-ink"
                        >
                          {acc}
                        </span>
                      ))}
                    </div>
                  </button>
                );
              })}
            </div>
            <div className="lg:col-span-7">
              {templateSurface ? (
                <A2UISurface
                  key={templateSurface.surfaceId}
                  surface={templateSurface}
                  onDataChange={(k, v) =>
                    setTemplateFormData((prev) => ({ ...prev, [k]: v }))
                  }
                  onAction={handleA2UIAction}
                  busyActionId={busyAction}
                />
              ) : (
                <p className="text-sm text-muted">
                  {locale === 'zh' ? '连接控制平面后加载模板。' : 'Connect to load templates.'}
                </p>
              )}
            </div>
          </div>
        )}

        {/* JOBS */}
        {nav === 'jobs' && (
          <div className="rounded-2xl border border-hairline bg-surface overflow-hidden">
            {jobs.length === 0 ? (
              <p className="p-8 text-sm text-muted">{t.empty.jobs}</p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-hairline bg-canvas/60 text-muted">
                    <tr>
                      <th className="px-5 py-3 font-medium">Job ID</th>
                      <th className="px-5 py-3 font-medium">Template</th>
                      <th className="px-5 py-3 font-medium">Accelerator</th>
                      <th className="px-5 py-3 font-medium">Status</th>
                      <th className="px-5 py-3 font-medium">Cleanup</th>
                      <th className="px-5 py-3 font-medium text-right">Est. CU</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-hairline">
                    {jobs.map((job) => (
                      <tr
                        key={job.id}
                        onClick={() => setSelectedJobId(job.id)}
                        className="cursor-pointer hover:bg-canvas/70 transition-colors"
                      >
                        <td className="px-5 py-3.5 font-mono text-ink">{job.id.slice(0, 8)}</td>
                        <td className="px-5 py-3.5 font-medium text-ink">
                          {job.template_name ?? 'custom-script'}
                        </td>
                        <td className="px-5 py-3.5 font-mono text-muted">
                          {String(job.payload.accelerator ?? 'CPU')}
                        </td>
                        <td className="px-5 py-3.5">
                          <span
                            className={`rounded-full border px-2.5 py-0.5 font-mono text-[11px] ${statusBadgeClass(
                              job.status
                            )}`}
                          >
                            {job.status}
                          </span>
                        </td>
                        <td className="px-5 py-3.5 font-mono text-muted">
                          {job.runtime_cleanup_state}
                        </td>
                        <td className="px-5 py-3.5 text-right font-mono tabular">
                          {job.estimated_cu.toFixed(3)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}

        {/* RUNTIMES */}
        {nav === 'runtimes' && (
          <div className="rounded-2xl border border-hairline bg-surface overflow-hidden">
            {runtimes.length === 0 ? (
              <p className="p-8 text-sm text-muted">{t.empty.runtimes}</p>
            ) : (
              <div className="divide-y divide-hairline">
                {runtimes.map((rt) => (
                  <div
                    key={rt.id}
                    className="px-5 py-4 flex flex-wrap items-center justify-between gap-4"
                  >
                    <div>
                      <div className="flex items-center gap-2.5">
                        <span className="font-mono text-xs font-semibold text-ink">
                          {rt.provider_runtime_id ?? rt.attempt_token}
                        </span>
                        <span className="rounded-md bg-subtle px-2 py-0.5 font-mono text-[11px]">
                          {rt.accelerator}
                        </span>
                      </div>
                      <div className="mt-1 font-mono text-[11px] text-muted">
                        account: {rt.account_id} · token: {rt.attempt_token}
                      </div>
                    </div>
                    <div className="flex items-center gap-3">
                      <span
                        className={`rounded-full border px-2.5 py-0.5 font-mono text-[11px] ${statusBadgeClass(
                          rt.state
                        )}`}
                      >
                        {rt.state}
                      </span>
                      {rt.state !== 'stopped' && (
                        <button
                          type="button"
                          onClick={async () => {
                            try {
                              await client.stopRuntime(rt.id);
                              notify('ok', `Stopped ${rt.attempt_token}`);
                              await refreshAll();
                            } catch (err) {
                              notify('danger', String(err));
                            }
                          }}
                          className="rounded-lg border border-danger/40 px-3 py-1 text-xs font-medium text-danger hover:bg-danger/10"
                        >
                          {t.actions.stop}
                        </button>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* ACCOUNTS */}
        {nav === 'accounts' && (
          <div className="space-y-6">
            {providers.length > 0 && (
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                {providers.map((p) => (
                  <div
                    key={p.name}
                    className="rounded-2xl border border-hairline bg-surface p-4 space-y-2.5"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-xs font-semibold uppercase tracking-wider text-ink">
                        {p.name}
                      </span>
                      <span className="rounded-full border border-ok/25 bg-ok/10 px-2 py-0.5 font-mono text-[10px] text-ok">
                        {p.supports_usage_query ? 'Metered' : 'Self-Hosted'}
                      </span>
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {p.accelerators.map((accName) => (
                        <span
                          key={accName}
                          className="rounded-md border border-hairline bg-canvas px-2 py-0.5 font-mono text-[10px] text-muted"
                        >
                          {accName}
                        </span>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            )}

            <form
              className="rounded-2xl border border-hairline bg-surface p-5 space-y-3"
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
                  await client.createAccount(
                    newAccId.trim(),
                    newAccLabel.trim(),
                    newAccProvider,
                    creds
                  );
                  setNewAccId('');
                  setNewAccLabel('');
                  setNewAccApiKey('');
                  notify('ok', `Account registered (${newAccProvider})`);
                  await refreshAll();
                } catch (err) {
                  notify('danger', err instanceof Error ? err.message : String(err));
                }
              }}
            >
              <div className="flex flex-col sm:flex-row gap-3">
                <select
                  value={newAccProvider}
                  onChange={(e) => setNewAccProvider(e.target.value)}
                  aria-label="Compute Provider"
                  className="rounded-xl border border-hairline bg-canvas px-3 py-2 font-mono text-xs text-ink"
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
                <input
                  value={newAccId}
                  onChange={(e) => setNewAccId(e.target.value)}
                  placeholder="Account ID (e.g. acc-primary)"
                  className="rounded-xl border border-hairline bg-canvas px-3 py-2 font-mono text-xs"
                />
                <input
                  value={newAccLabel}
                  onChange={(e) => setNewAccLabel(e.target.value)}
                  placeholder="Label (e.g. Google AI Ultra / Local GPU)"
                  className="flex-1 rounded-xl border border-hairline bg-canvas px-3 py-2 text-xs"
                />
                <button
                  type="submit"
                  className="rounded-xl bg-signal px-4 py-2 text-xs font-semibold text-white"
                >
                  {locale === 'zh' ? '登记账号' : 'Register Account'}
                </button>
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
                  className="w-full rounded-xl border border-hairline bg-canvas px-3 py-2 font-mono text-xs"
                />
              )}
              {newAccProvider === 'ssh' && (
                <p className="font-mono text-[11px] text-muted">
                  {locale === 'zh'
                    ? '提示：为避免私钥经过浏览器，SSH 私钥与 known_hosts 请使用 CLI：colab-casa accounts create <id> <label> --provider ssh --credentials-file ssh.json'
                    : 'Tip: To avoid pasting private keys in the browser, register SSH credentials via CLI: colab-casa accounts create <id> <label> --provider ssh --credentials-file ssh.json'}
                </p>
              )}
            </form>

            <div className="rounded-2xl border border-hairline bg-surface divide-y divide-hairline">
              {accounts.length === 0 ? (
                <p className="p-6 text-sm text-muted">{t.empty.accounts}</p>
              ) : (
                accounts.map((acc) => (
                  <div
                    key={acc.id}
                    className="px-5 py-4 flex flex-wrap items-center justify-between gap-4"
                  >
                    <div>
                      <div className="flex items-center gap-2.5">
                        <span className="font-mono text-sm font-semibold text-ink">
                          {acc.id}
                        </span>
                        <span className="rounded-md border border-hairline bg-canvas px-2 py-0.5 font-mono text-[10px] uppercase text-muted">
                          {acc.provider}
                        </span>
                        <span className="text-sm text-muted">{acc.label}</span>
                      </div>
                      <div className="mt-1 font-mono text-xs text-muted tabular">
                        Balance: {acc.cu_balance !== null ? `${acc.cu_balance.toFixed(2)} CU` : '—'}
                      </div>
                    </div>
                    <div className="flex items-center gap-2.5">
                      <span
                        className={`rounded-full border px-2.5 py-0.5 font-mono text-[11px] ${statusBadgeClass(
                          acc.status
                        )}`}
                      >
                        {acc.status}
                      </span>
                      <button
                        type="button"
                        onClick={async () => {
                          try {
                            const res = await client.syncUsage(acc.id);
                            notify('ok', `Balance synced: ${res.cu_balance} CU`);
                            await refreshAll();
                          } catch (err) {
                            notify('danger', err instanceof Error ? err.message : String(err));
                          }
                        }}
                        className="rounded-lg border border-hairline px-3 py-1.5 text-xs font-medium text-ink hover:bg-subtle"
                      >
                        {t.actions.syncUsage}
                      </button>
                      {acc.status === 'frozen' && (
                        <button
                          type="button"
                          onClick={async () => {
                            try {
                              await client.unfreezeAccount(acc.id);
                              notify('ok', `Account ${acc.id} unfrozen`);
                              await refreshAll();
                            } catch (err) {
                              notify('danger', err instanceof Error ? err.message : String(err));
                            }
                          }}
                          className="rounded-lg bg-signal px-3 py-1.5 text-xs font-semibold text-white"
                        >
                          {t.actions.unfreeze}
                        </button>
                      )}
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        )}
        </>
        )}
      </main>

      {/* Slide-Over Job Inspector Drawer (Logs + Artifacts + Bounded Cancel) */}
      {selectedJob && (
        <div className="fixed inset-0 z-50 flex justify-end bg-ink/25 backdrop-blur-[2px]">
          <div className="w-full max-w-xl bg-surface border-l border-hairline h-full flex flex-col animate-surface">
            <div className="px-6 py-5 border-b border-hairline flex items-center justify-between">
              <div>
                <h2 className="font-mono text-sm font-semibold text-ink">
                  {selectedJob.id}
                </h2>
                <div className="mt-1 flex items-center gap-2">
                  <span
                    className={`rounded-full border px-2 py-0.5 font-mono text-[11px] ${statusBadgeClass(
                      selectedJob.status
                    )}`}
                  >
                    {selectedJob.status}
                  </span>
                  <span className="font-mono text-[11px] text-muted">
                    cleanup: {selectedJob.runtime_cleanup_state}
                  </span>
                </div>
              </div>
              <button
                type="button"
                onClick={() => setSelectedJobId(null)}
                className="rounded-lg p-1.5 text-muted hover:text-ink"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto p-6 space-y-6">
              {selectedJob.error_message && (
                <div className="rounded-xl border border-danger/30 bg-danger/5 p-3.5 text-xs text-danger">
                  <div className="font-mono font-semibold">{selectedJob.error_code}</div>
                  <div className="mt-1">{selectedJob.error_message}</div>
                </div>
              )}

              {/* Live Log Terminal */}
              <div className="space-y-2">
                <div className="flex items-center gap-2 text-xs font-medium text-muted">
                  <Terminal className="h-3.5 w-3.5" />
                  <span>Sanitized Execution Logs</span>
                </div>
                <pre className="h-64 overflow-auto rounded-xl border border-hairline bg-canvas p-4 font-mono text-[11px] leading-relaxed text-ink">
                  {jobLogsQ.data?.content || 'Waiting for log output...'}
                </pre>
              </div>

              {/* Artifacts */}
              <div className="space-y-2">
                <div className="text-xs font-medium text-muted">Artifacts (SHA-256 Verified)</div>
                {(jobArtifactsQ.data ?? []).length === 0 ? (
                  <p className="text-xs text-muted">No artifacts recorded.</p>
                ) : (
                  <div className="divide-y divide-hairline rounded-xl border border-hairline">
                    {(jobArtifactsQ.data as ArtifactRecord[]).map((art) => (
                      <div
                        key={art.id}
                        className="px-3.5 py-2.5 flex items-center justify-between gap-3 text-xs"
                      >
                        <div className="min-w-0">
                          <div className="font-mono font-medium text-ink truncate">
                            {art.filename}
                          </div>
                          <div className="font-mono text-[10px] text-muted tabular">
                            {art.direction} · {art.size_bytes} B · {art.sha256.slice(0, 12)}
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={async () => {
                            try {
                              await client.downloadArtifact(art.id, art.filename);
                            } catch (err) {
                              notify('danger', err instanceof Error ? err.message : String(err));
                            }
                          }}
                          className="inline-flex items-center gap-1 rounded-lg border border-hairline px-2.5 py-1 text-[11px] font-medium text-ink hover:bg-subtle transition-colors"
                        >
                          <Download className="h-3 w-3" />
                          {t.actions.download}
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>

            {['queued', 'provisioning', 'uploading', 'running', 'downloading'].includes(
              selectedJob.status
            ) && (
              <div className="p-4 border-t border-hairline flex justify-end">
                <button
                  type="button"
                  onClick={async () => {
                    try {
                      await client.cancelJob(selectedJob.id);
                      notify('ok', 'Cancel requested');
                      await refreshAll();
                    } catch (err) {
                      notify('danger', err instanceof Error ? err.message : String(err));
                    }
                  }}
                  className="rounded-xl bg-danger px-4 py-2 text-xs font-semibold text-white"
                >
                  {t.actions.cancel}
                </button>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};

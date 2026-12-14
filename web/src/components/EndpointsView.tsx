import {
  CaretDown,
  Lightning,
  MagnifyingGlass,
  MoonStars,
  Play,
  Plus,
  Trash,
  X,
} from '@phosphor-icons/react';
import React, { useEffect, useMemo, useState } from 'react';
import type {
  AccountRecord,
  ApiClient,
  ModelEndpointRecord,
} from '../lib/api';
import { formatEndpointState, type Locale } from '../lib/i18n';
import { ModelBrandLogo, resolveLogoKeyForModelId } from './ModelBrandLogo';
import {
  FULL_MODEL_CATALOG,
  type EndpointPrefill,
} from './QuickStartView';
import {
  Pagination,
  TABLE_PAGE_SIZES,
  useClientPagination,
} from './ui/Pagination';
import { Badge, Button, Card, EmptyState, ErrorNotice } from './ui/primitives';

const ENDPOINT_PRESET_PAGE_SIZES = [8, 16, 36] as const;

interface EndpointPresetItem {
  id: string;
  name: string;
  shortName: string;
  vendor: string;
  capability: 'embedding' | 'rerank' | 'llm';
  engine: 'auto' | 'vllm' | 'strata' | 'magnitude';
  model_name: string;
  quantization: string;
  accelerator: 'T4' | 'L4' | 'A100' | 'G4';
  t4Fit: boolean;
  idle_ttl_seconds: number;
  max_daily_cu: number;
  descZh: string;
  descEn: string;
}

const ALL_ENDPOINT_PRESETS: EndpointPresetItem[] = FULL_MODEL_CATALOG.filter(
  (m): m is typeof m & { endpointCap: 'embedding' | 'rerank' | 'llm' } =>
    Boolean(m.endpointCap)
).map((m) => {
  const quant = m.defaultQuant === 'awq-4bit' ? 'awq' : m.defaultQuant;
  const maxDailyCu =
    m.preferredGpu === 'G4'
      ? 12.0
      : m.preferredGpu === 'A100'
        ? 12.0
        : m.preferredGpu === 'L4'
          ? 8.0
          : 5.0;
  return {
    id:
      m.endpointSlug ??
      `ep-${m.id.split('/').pop()?.toLowerCase().replace(/[^a-z0-9]+/g, '-').slice(0, 28) ?? 'model'}`,
    name: `${m.shortName} (${m.preferredGpu})`,
    shortName: m.shortName,
    vendor: m.vendor,
    capability: m.endpointCap,
    engine: m.endpointEngine ?? 'auto',
    model_name: m.id,
    quantization: quant,
    accelerator: m.preferredGpu,
    t4Fit: m.t4Fit,
    idle_ttl_seconds: m.endpointEngine === 'strata' || m.endpointEngine === 'magnitude' ? 600 : 300,
    max_daily_cu: maxDailyCu,
    descZh: m.descZh,
    descEn: m.descEn,
  };
});

function endpointTone(state: string) {
  if (state === 'warm') return 'ok' as const;
  if (state === 'warming' || state === 'stopping') return 'warn' as const;
  if (state === 'error') return 'danger' as const;
  return 'neutral' as const;
}

interface EndpointsViewProps {
  client: ApiClient;
  locale: Locale;
  hasAdminScope: boolean;
  accounts: AccountRecord[];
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
  accounts,
  endpoints,
  prefill,
  onConsumePrefill,
  isLoading,
  onNotify,
  onRefresh,
}) => {
  const [epId, setEpId] = useState('ep-embeddinggemma-2');
  const [epName, setEpName] = useState('EmbeddingGemma 2 (T4)');
  const [capability, setCapability] = useState<'embedding' | 'rerank' | 'llm'>('embedding');
  const [engine, setEngine] = useState<'auto' | 'vllm' | 'strata' | 'magnitude'>('auto');
  const [accountId, setAccountId] = useState(accounts[0]?.id ?? '');
  const [modelName, setModelName] = useState('google/embeddinggemma-2');
  const [quantization, setQuantization] = useState('fp16');
  const [accelerator, setAccelerator] = useState('T4');
  const [idleTtl, setIdleTtl] = useState(300);
  const [maxDailyCu, setMaxDailyCu] = useState(4.0);

  useEffect(() => {
    if (!prefill) return;
    setEpId(prefill.id);
    setEpName(prefill.name);
    setCapability(prefill.capability);
    setEngine(prefill.engine ?? 'auto');
    setModelName(prefill.model_name);
    setQuantization(prefill.quantization);
    setAccelerator(prefill.accelerator);
    setIdleTtl(prefill.idle_ttl_seconds);
    setMaxDailyCu(prefill.max_daily_cu);
    onConsumePrefill?.();
  }, [prefill, onConsumePrefill]);
  const [creating, setCreating] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);

  // Built-in Playground state
  const [testEpId, setTestEpId] = useState<string>('');
  const [testInput, setTestInput] = useState<string>(
    'Linux kernel epoll event loop optimization'
  );
  const [testDocs, setTestDocs] = useState<string>(
    'Cooking pasta recipe\nLinux kernel epoll tuning guide\nNginx worker connections'
  );
  const [testing, setTesting] = useState(false);
  const [testOutput, setTestOutput] = useState<string | null>(null);
  const [testError, setTestError] = useState<string | null>(null);

  const activeAcc = accountId || accounts[0]?.id || '';
  const selectedTestEp =
    endpoints.find((e) => e.id === testEpId) ?? endpoints[0] ?? null;

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeAcc || !epId.trim() || !epName.trim() || !modelName.trim()) return;
    setCreating(true);
    try {
      await client.createEndpoint({
        id: epId.trim(),
        name: epName.trim(),
        capability,
        engine,
        account_id: activeAcc,
        model_name: modelName.trim(),
        quantization,
        accelerator,
        idle_ttl_seconds: idleTtl,
        max_session_seconds: 3600,
        max_daily_cu: maxDailyCu,
      });
      onNotify(
        'ok',
        locale === 'zh'
          ? `端点 ${epId.trim()} 已创建（默认休眠 0 CU）`
          : `Endpoint ${epId.trim()} created (sleeping, 0 CU)`
      );
      await onRefresh();
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setCreating(false);
    }
  };

  const handleRunPlayground = async () => {
    if (!selectedTestEp) return;
    setTesting(true);
    setTestError(null);
    setTestOutput(null);
    try {
      let res: Record<string, unknown>;
      if (selectedTestEp.capability === 'embedding') {
        res = await client.invokeEndpointEmbeddings(selectedTestEp.id, [testInput]);
      } else if (selectedTestEp.capability === 'rerank') {
        const docs = testDocs
          .split('\n')
          .map((s) => s.trim())
          .filter(Boolean);
        res = await client.invokeEndpointRerank(selectedTestEp.id, testInput, docs);
      } else {
        res = await client.invokeEndpointChat(selectedTestEp.id, testInput);
      }
      // Trim long embedding vector arrays for readability
      const preview = JSON.stringify(
        res,
        (k, v) => (k === 'embedding' && Array.isArray(v) && v.length > 6 ? [...v.slice(0, 6), `... (${v.length} dims)`] : v),
        2
      );
      setTestOutput(preview);
      await onRefresh();
    } catch (err) {
      setTestError(err instanceof Error ? err.message : String(err));
    } finally {
      setTesting(false);
    }
  };

  const [presetCapFilter, setPresetCapFilter] = useState<'all' | 'embedding' | 'rerank' | 'llm'>('all');
  const [presetGpuFilter, setPresetGpuFilter] = useState<'all' | 'T4' | 'L4' | 'G4' | 'A100'>('all');
  const [presetSearch, setPresetSearch] = useState('');

  const presetCapCounts = useMemo(() => {
    const counts = { all: ALL_ENDPOINT_PRESETS.length, embedding: 0, rerank: 0, llm: 0 };
    for (const p of ALL_ENDPOINT_PRESETS) {
      counts[p.capability] += 1;
    }
    return counts;
  }, []);

  const filteredPresets = useMemo(() => {
    const q = presetSearch.trim().toLowerCase();
    return ALL_ENDPOINT_PRESETS.filter((p) => {
      if (presetCapFilter !== 'all' && p.capability !== presetCapFilter) return false;
      if (presetGpuFilter === 'T4' && !p.t4Fit) return false;
      if (presetGpuFilter === 'L4' && p.accelerator !== 'L4') return false;
      if (presetGpuFilter === 'G4' && p.accelerator !== 'G4') return false;
      if (presetGpuFilter === 'A100' && p.accelerator !== 'A100') return false;
      if (!q) return true;
      return (
        p.name.toLowerCase().includes(q) ||
        p.model_name.toLowerCase().includes(q) ||
        p.vendor.toLowerCase().includes(q) ||
        p.descZh.toLowerCase().includes(q) ||
        p.descEn.toLowerCase().includes(q)
      );
    });
  }, [presetCapFilter, presetGpuFilter, presetSearch]);

  const presetsPagination = useClientPagination(
    filteredPresets,
    8,
    ENDPOINT_PRESET_PAGE_SIZES,
    `${presetCapFilter}|${presetGpuFilter}|${presetSearch}`
  );
  const endpointsPagination = useClientPagination(endpoints, 10, TABLE_PAGE_SIZES);

  return (
    <div className="space-y-5 animate-panel">
      {/* Create On-Demand Endpoint */}
      <Card className="p-5 sm:p-6 space-y-4">
        <div className="space-y-3 border-b border-hairline pb-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <Lightning className="h-4 w-4 text-brand" weight="duotone" />
              <h2 className="text-base font-semibold text-ink">
                {locale === 'zh'
                  ? '创建 Scale-to-Zero 按需模型端点'
                  : 'Create Scale-to-Zero Model Endpoint'}
              </h2>
              <Badge tone="neutral" mono={false}>
                {locale === 'zh'
                  ? `同步全量 ${ALL_ENDPOINT_PRESETS.length} 款模型`
                  : `${ALL_ENDPOINT_PRESETS.length} Catalog Models`}
              </Badge>
            </div>

            <div className="relative w-full sm:w-64">
              <MagnifyingGlass className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
              <input
                type="text"
                value={presetSearch}
                onChange={(e) => setPresetSearch(e.target.value)}
                placeholder={
                  locale === 'zh' ? '搜索 35 款支持端点的模型…' : 'Search 35 endpoint models…'
                }
                aria-label={locale === 'zh' ? '搜索端点预设模型' : 'Search endpoint presets'}
                className="h-9 w-full rounded-xl border border-hairline bg-canvas pl-8 pr-8 text-sm text-ink placeholder:text-muted focus:border-brand focus:bg-surface focus:outline-none transition-colors"
              />
              {presetSearch && (
                <button
                  type="button"
                  onClick={() => setPresetSearch('')}
                  aria-label={locale === 'zh' ? '清除搜索' : 'Clear search'}
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 text-muted hover:text-ink cursor-pointer"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
          </div>

          {/* Capability + GPU filter bar synced with QuickStart catalog */}
          <div
            className="flex flex-wrap items-center justify-between gap-2"
            data-testid="endpoint-preset-filters"
          >
            <div className="flex flex-wrap items-center gap-1">
              {(
                [
                  { id: 'all', zh: '全部', en: 'All' },
                  { id: 'embedding', zh: 'Embedding 向量', en: 'Embedding' },
                  { id: 'rerank', zh: 'Rerank 精排', en: 'Rerank' },
                  { id: 'llm', zh: 'LLM / 翻译 / 视觉对话', en: 'LLM / Chat' },
                ] as const
              ).map((tab) => {
                const active = presetCapFilter === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    data-ep-cap={tab.id}
                    onClick={() => setPresetCapFilter(tab.id)}
                    className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-[13px] transition-colors cursor-pointer ${
                      active
                        ? 'bg-brand-soft text-brand font-medium'
                        : 'text-muted hover:bg-subtle hover:text-ink'
                    }`}
                  >
                    <span>{locale === 'zh' ? tab.zh : tab.en}</span>
                    <span className="font-mono text-xs opacity-75 tabular">
                      {presetCapCounts[tab.id]}
                    </span>
                  </button>
                );
              })}
            </div>

            <div className="inline-flex items-center gap-0.5 rounded-lg border border-hairline bg-canvas p-0.5">
              {(
                [
                  { id: 'all', label: locale === 'zh' ? '全卡' : 'All' },
                  { id: 'T4', label: 'T4' },
                  { id: 'L4', label: 'L4' },
                  { id: 'G4', label: 'G4' },
                  { id: 'A100', label: 'A100' },
                ] as const
              ).map((g) => (
                <button
                  key={g.id}
                  type="button"
                  onClick={() => setPresetGpuFilter(g.id)}
                  className={`rounded-md px-2 py-1 font-mono text-xs transition-colors cursor-pointer ${
                    presetGpuFilter === g.id
                      ? 'bg-surface text-brand font-medium shadow-xs'
                      : 'text-muted hover:text-ink'
                  }`}
                >
                  {g.label}
                </button>
              ))}
            </div>
          </div>

          {filteredPresets.length === 0 ? (
            <p className="py-3 text-sm text-muted">
              {locale === 'zh'
                ? '没有匹配当前筛选条件的预设模型，也可在下方直接输入任意 Hugging Face 模型 ID。'
                : 'No preset matches current filters. You can also enter any Hugging Face model ID below.'}
            </p>
          ) : (
            <div
              className="flex flex-wrap items-center gap-2"
              data-testid="endpoint-presets-list"
            >
              {presetsPagination.pageItems.map((p) => {
                const selected = modelName === p.model_name;
                return (
                  <button
                    key={p.id}
                    type="button"
                    data-ep-preset={p.id}
                    onClick={() => {
                      setEpId(p.id);
                      setEpName(p.name);
                      setCapability(p.capability);
                      setEngine(p.engine);
                      setModelName(p.model_name);
                      setQuantization(p.quantization);
                      setAccelerator(p.accelerator);
                      setIdleTtl(p.idle_ttl_seconds);
                      setMaxDailyCu(p.max_daily_cu);
                    }}
                    className={`inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-[13px] transition-all active:scale-[0.98] cursor-pointer ${
                      selected
                        ? 'border-brand bg-brand-soft text-brand font-medium'
                        : 'border-hairline bg-canvas text-secondary hover:border-brand/50 hover:bg-brand-soft/50 hover:text-ink'
                    }`}
                  >
                    <ModelBrandLogo logoKey={resolveLogoKeyForModelId(p.model_name)} size="xs" />
                    <span>{p.shortName}</span>
                    <span className="font-mono text-xs opacity-70">{p.accelerator}</span>
                  </button>
                );
              })}
            </div>
          )}

          <Pagination
            page={presetsPagination.page}
            pageSize={presetsPagination.pageSize}
            totalItems={presetsPagination.totalItems}
            onPageChange={presetsPagination.setPage}
            onPageSizeChange={presetsPagination.setPageSize}
            pageSizeOptions={presetsPagination.pageSizeOptions}
            locale={locale}
            variant="inline"
            compact
            testId="pagination-endpoint-presets"
          />
        </div>

        {!hasAdminScope ? (
          <p className="text-sm text-muted">
            {locale === 'zh'
              ? '创建或删除模型端点需要 endpoints:manage 或 admin 作用域。'
              : 'Creating or deleting endpoints requires endpoints:manage or admin scope.'}
          </p>
        ) : (
          <form className="space-y-3" onSubmit={(e) => void handleCreate(e)}>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
              <label className="block space-y-1">
                <span className="text-sm font-medium text-secondary">Endpoint ID</span>
                <input
                  value={epId}
                  onChange={(e) => setEpId(e.target.value)}
                  placeholder="ep-embeddinggemma-2"
                  className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors"
                />
              </label>
              <label className="block space-y-1">
                <span className="text-sm font-medium text-secondary">
                  {locale === 'zh' ? '显示名称' : 'Display Name'}
                </span>
                <input
                  value={epName}
                  onChange={(e) => setEpName(e.target.value)}
                  className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors"
                />
              </label>
              <label className="block space-y-1">
                <span className="text-sm font-medium text-secondary">
                  {locale === 'zh' ? '能力类型' : 'Capability'}
                </span>
                <div className="relative">
                  <select
                    value={capability}
                    onChange={(e) =>
                      setCapability(e.target.value as 'embedding' | 'rerank' | 'llm')
                    }
                    className="h-10 w-full appearance-none rounded-xl border border-hairline bg-canvas pl-3 pr-7 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors cursor-pointer"
                  >
                    <option value="embedding">embedding (OpenAI)</option>
                    <option value="rerank">rerank (Cohere/Jina)</option>
                    <option value="llm">llm (OpenAI Chat)</option>
                  </select>
                  <CaretDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                </div>
              </label>
              <label className="block space-y-1">
                <span className="text-sm font-medium text-secondary">
                  {locale === 'zh' ? '绑定账号' : 'Account'}
                </span>
                <div className="relative">
                  <select
                    value={activeAcc}
                    onChange={(e) => setAccountId(e.target.value)}
                    className="h-10 w-full appearance-none rounded-xl border border-hairline bg-canvas pl-3 pr-7 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors cursor-pointer"
                  >
                    {accounts.length === 0 ? (
                      <option value="">
                        {locale === 'zh' ? '请先登记账号' : 'No accounts'}
                      </option>
                    ) : (
                      accounts.map((a) => (
                        <option key={a.id} value={a.id}>
                          {a.id} ({a.provider})
                        </option>
                      ))
                    )}
                  </select>
                  <CaretDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                </div>
              </label>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-12 gap-3 items-end">
              <label className="block space-y-1 lg:col-span-4">
                <span className="text-sm font-medium text-secondary">
                  {locale === 'zh' ? 'Hugging Face 模型 ID' : 'HF Model ID'}
                </span>
                <input
                  value={modelName}
                  onChange={(e) => setModelName(e.target.value)}
                  list="casa-endpoint-models"
                  className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors"
                />
                <datalist id="casa-endpoint-models">
                  {ALL_ENDPOINT_PRESETS.map((p) => (
                    <option key={p.id} value={p.model_name}>
                      {p.shortName} ({p.capability} · {p.accelerator})
                    </option>
                  ))}
                </datalist>
              </label>
              <label className="block space-y-1 lg:col-span-4">
                <span className="text-sm font-medium text-secondary">GPU / Quant / Engine</span>
                <div className="grid grid-cols-3 gap-1.5">
                  <div className="relative">
                    <select
                      value={accelerator}
                      onChange={(e) => setAccelerator(e.target.value)}
                      className="h-10 w-full appearance-none rounded-xl border border-hairline bg-canvas pl-2.5 pr-6 font-mono text-[13px] text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors cursor-pointer"
                    >
                      {['T4', 'L4', 'A100', 'G4', 'H100', 'CPU'].map((g) => (
                        <option key={g} value={g}>
                          {g}
                        </option>
                      ))}
                    </select>
                    <CaretDown className="pointer-events-none absolute right-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                  </div>
                  <div className="relative">
                    <select
                      value={quantization}
                      onChange={(e) => setQuantization(e.target.value)}
                      className="h-10 w-full appearance-none rounded-xl border border-hairline bg-canvas pl-2.5 pr-6 font-mono text-[13px] text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors cursor-pointer"
                    >
                      {['auto', 'fp16', 'bf16', 'awq', 'fp8'].map((q) => (
                        <option key={q} value={q}>
                          {q}
                        </option>
                      ))}
                    </select>
                    <CaretDown className="pointer-events-none absolute right-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                  </div>
                  <div className="relative">
                    <select
                      value={engine}
                      onChange={(e) =>
                        setEngine(e.target.value as 'auto' | 'vllm' | 'strata' | 'magnitude')
                      }
                      className="h-10 w-full appearance-none rounded-xl border border-hairline bg-canvas pl-2.5 pr-6 font-mono text-[13px] text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors cursor-pointer"
                    >
                      <option value="auto">auto</option>
                      <option value="vllm">vllm</option>
                      <option value="strata">strata</option>
                      <option value="magnitude">magnitude</option>
                    </select>
                    <CaretDown className="pointer-events-none absolute right-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                  </div>
                </div>
              </label>
              <label className="block space-y-1 lg:col-span-2">
                <span className="text-sm font-medium text-secondary whitespace-nowrap">
                  {locale === 'zh' ? '休眠(秒) / 日上限' : 'TTL(s) / Max CU'}
                </span>
                <div className="grid grid-cols-2 gap-1.5">
                  <input
                    type="number"
                    min={60}
                    max={900}
                    value={idleTtl}
                    onChange={(e) => setIdleTtl(Number(e.target.value) || 300)}
                    className="h-10 rounded-xl border border-hairline bg-canvas px-2.5 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors"
                  />
                  <input
                    type="number"
                    min={0.5}
                    max={500}
                    step={0.5}
                    value={maxDailyCu}
                    onChange={(e) => setMaxDailyCu(Number(e.target.value) || 5)}
                    className="h-10 rounded-xl border border-hairline bg-canvas px-2.5 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors"
                  />
                </div>
              </label>
              <Button
                type="submit"
                variant="primary"
                disabled={creating || !activeAcc}
                className="lg:col-span-2 w-full"
              >
                <Plus className="h-4 w-4" />
                {creating ? '...' : locale === 'zh' ? '创建端点' : 'Create'}
              </Button>
            </div>
          </form>
        )}
      </Card>

      {/* Endpoints List + Live Playground */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        <Card className="xl:col-span-7 overflow-hidden">
          <div className="flex items-center justify-between border-b border-hairline px-4 py-3">
            <h2 className="text-sm font-semibold text-ink">
              {locale === 'zh' ? '已配置模型端点' : 'Configured Model Endpoints'}
            </h2>
            <span className="font-mono text-[13px] text-muted tabular">
              {endpoints.length} {locale === 'zh' ? '个端点' : 'total'}
            </span>
          </div>
          {isLoading ? (
            <div className="p-5 space-y-2.5">
              <div className="h-14 rounded bg-subtle animate-pulse" />
            </div>
          ) : endpoints.length === 0 ? (
            <EmptyState
              compact
              icon={<Lightning className="h-4 w-4" />}
              title={locale === 'zh' ? '暂无按需模型端点' : 'No Endpoints Yet'}
              description={
                locale === 'zh'
                  ? '从上方 35 款全量模型预设（Embedding / Rerank / LLM）一键创建按需端点，平时 0 CU 休眠，调用时自动拉起。'
                  : 'Pick from 35 catalog presets above to create an Embedding, Rerank, or LLM Scale-to-Zero endpoint.'
              }
            />
          ) : (
            <>
              <div className="divide-y divide-hairline">
                {endpointsPagination.pageItems.map((ep) => (
                <div
                  key={ep.id}
                  className="p-4 flex flex-wrap items-center justify-between gap-3"
                >
                  <div className="flex items-center gap-2.5 min-w-0">
                    <ModelBrandLogo
                      logoKey={resolveLogoKeyForModelId(ep.model_name)}
                      size="md"
                      active={ep.state === 'warm'}
                    />
                    <div className="min-w-0 space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-mono text-sm font-semibold text-ink">
                          {ep.id}
                        </span>
                        <Badge tone="brand">{ep.capability}</Badge>
                        {ep.engine && ep.engine !== 'auto' && (
                          <Badge tone="neutral">{ep.engine}</Badge>
                        )}
                        <Badge tone={endpointTone(ep.state)} mono={false}>
                          {formatEndpointState(ep.state, locale)}
                        </Badge>
                      </div>
                      <div className="font-mono text-[13px] text-muted truncate">
                        {ep.model_name} · {ep.accelerator} ({ep.quantization}) · TTL{' '}
                        {ep.idle_ttl_seconds}s · {ep.daily_estimated_cu.toFixed(2)}/
                        {ep.max_daily_cu.toFixed(1)} CU
                      </div>
                    </div>
                  </div>

                  <div className="flex items-center gap-1.5">
                    {ep.state !== 'warm' ? (
                      <Button
                        variant="secondary"
                        size="sm"
                        disabled={busyId === ep.id}
                        onClick={async () => {
                          setBusyId(ep.id);
                          try {
                            await client.wakeEndpoint(ep.id);
                            onNotify('ok', `Endpoint ${ep.id} is now warm`);
                            await onRefresh();
                          } catch (err) {
                            onNotify(
                              'danger',
                              err instanceof Error ? err.message : String(err)
                            );
                          } finally {
                            setBusyId(null);
                          }
                        }}
                      >
                        <Play className="h-3.5 w-3.5 text-brand" />
                        {locale === 'zh' ? '预热' : 'Wake'}
                      </Button>
                    ) : (
                      <Button
                        variant="secondary"
                        size="sm"
                        disabled={busyId === ep.id || !hasAdminScope}
                        onClick={async () => {
                          setBusyId(ep.id);
                          try {
                            await client.sleepEndpoint(ep.id);
                            onNotify('ok', `Endpoint ${ep.id} slept (0 CU)`);
                            await onRefresh();
                          } catch (err) {
                            onNotify(
                              'danger',
                              err instanceof Error ? err.message : String(err)
                            );
                          } finally {
                            setBusyId(null);
                          }
                        }}
                      >
                        <MoonStars className="h-3.5 w-3.5" />
                        {locale === 'zh' ? '休眠释放' : 'Sleep'}
                      </Button>
                    )}

                    {hasAdminScope && (
                      <Button
                        variant="ghost"
                        size="sm"
                        disabled={busyId === ep.id}
                        onClick={async () => {
                          setBusyId(ep.id);
                          try {
                            await client.deleteEndpoint(ep.id);
                            onNotify('ok', `Deleted ${ep.id}`);
                            await onRefresh();
                          } catch (err) {
                            onNotify(
                              'danger',
                              err instanceof Error ? err.message : String(err)
                            );
                          } finally {
                            setBusyId(null);
                          }
                        }}
                        aria-label={`Delete ${ep.id}`}
                      >
                        <Trash className="h-3.5 w-3.5 text-danger" />
                      </Button>
                    )}
                  </div>
                </div>
              ))}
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

        {/* Built-in Live API Playground */}
        <Card className="xl:col-span-5 p-5 space-y-3.5">
          <div className="flex items-center justify-between border-b border-hairline pb-3">
            <h2 className="text-[15px] font-semibold text-ink">
              {locale === 'zh' ? '在线 API 快速试跑' : 'Live API Playground'}
            </h2>
            <Badge tone="neutral">OpenAI / Cohere</Badge>
          </div>

          {!selectedTestEp ? (
            <p className="text-sm text-muted">
              {locale === 'zh'
                ? '请先在左侧创建一个模型端点，即可在此直接测试标准兼容推理接口。'
                : 'Create an endpoint first to test standard compatible inference here.'}
            </p>
          ) : (
            <div className="space-y-3">
              <label className="block space-y-1">
                <span className="text-sm font-medium text-secondary">
                  {locale === 'zh' ? '测试端点' : 'Target Endpoint'}
                </span>
                <div className="relative">
                  <select
                    value={selectedTestEp.id}
                    onChange={(e) => setTestEpId(e.target.value)}
                    className="h-10 w-full appearance-none rounded-xl border border-hairline bg-canvas pl-3 pr-8 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors cursor-pointer"
                  >
                    {endpoints.map((ep) => (
                      <option key={ep.id} value={ep.id}>
                        {ep.id} ({ep.capability} · {ep.model_name})
                      </option>
                    ))}
                  </select>
                  <CaretDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                </div>
              </label>

              <label className="block space-y-1">
                <span className="text-sm font-medium text-secondary">
                  {selectedTestEp.capability === 'rerank'
                    ? 'Query'
                    : selectedTestEp.capability === 'embedding'
                      ? locale === 'zh'
                        ? '输入文本'
                        : 'Input Text'
                      : 'Prompt'}
                </span>
                <input
                  value={testInput}
                  onChange={(e) => setTestInput(e.target.value)}
                  className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors"
                />
              </label>

              {selectedTestEp.capability === 'rerank' && (
                <label className="block space-y-1">
                  <span className="text-sm font-medium text-secondary">
                    {locale === 'zh' ? '候选文档（每行一条）' : 'Documents (one per line)'}
                  </span>
                  <textarea
                    rows={3}
                    value={testDocs}
                    onChange={(e) => setTestDocs(e.target.value)}
                    className="w-full rounded-md border border-hairline bg-canvas p-2.5 font-mono text-sm text-ink focus:border-brand focus:outline-none"
                  />
                </label>
              )}

              <Button
                variant="primary"
                disabled={testing}
                onClick={() => void handleRunPlayground()}
                className="w-full"
              >
                <Play className="h-3.5 w-3.5" />
                {testing
                  ? locale === 'zh'
                    ? '调用中（若休眠将自动按需拉起）...'
                    : 'Invoking (auto-waking if sleeping)...'
                  : locale === 'zh'
                    ? `发送 ${selectedTestEp.capability} 请求`
                    : `Send ${selectedTestEp.capability} Request`}
              </Button>

              {testError && (
                <ErrorNotice
                  title={locale === 'zh' ? '调用失败' : 'Invocation Failed'}
                  message={testError}
                />
              )}

              {testOutput && (
                <pre className="max-h-56 overflow-auto rounded-md border border-hairline bg-canvas p-3 font-mono text-[13px] text-ink">
                  {testOutput}
                </pre>
              )}
            </div>
          )}
        </Card>
      </div>
    </div>
  );
};

import {
  CaretDown,
  Lightning,
  MoonStars,
  Play,
  Plus,
  Trash,
} from '@phosphor-icons/react';
import React, { useEffect, useState } from 'react';
import type {
  AccountRecord,
  ApiClient,
  ModelEndpointRecord,
} from '../lib/api';
import { formatEndpointState, type Locale } from '../lib/i18n';
import { ModelBrandLogo, resolveLogoKeyForModelId } from './ModelBrandLogo';
import type { EndpointPrefill } from './QuickStartView';
import {
  GRID_PAGE_SIZES,
  Pagination,
  TABLE_PAGE_SIZES,
  useClientPagination,
} from './ui/Pagination';
import { Badge, Button, Card, EmptyState, ErrorNotice } from './ui/primitives';

const ENDPOINT_PRESETS = [
  {
    id: 'ep-embeddinggemma-2',
    name: 'EmbeddingGemma 2 (T4)',
    capability: 'embedding' as const,
    model_name: 'google/embeddinggemma-2',
    quantization: 'fp16',
    accelerator: 'T4',
    idle_ttl_seconds: 300,
    max_daily_cu: 4.0,
  },
  {
    id: 'ep-jina-rerank-35',
    name: 'Jina Reranker v3.5 (T4)',
    capability: 'rerank' as const,
    model_name: 'jinaai/jina-reranker-v3.5',
    quantization: 'fp16',
    accelerator: 'T4',
    idle_ttl_seconds: 300,
    max_daily_cu: 4.0,
  },
  {
    id: 'ep-lfm3-1-7b',
    name: 'LFM3-1.7B (T4)',
    capability: 'llm' as const,
    model_name: 'LiquidAI/LFM3-1.7B',
    quantization: 'fp16',
    accelerator: 'T4',
    idle_ttl_seconds: 300,
    max_daily_cu: 5.0,
  },
  {
    id: 'ep-hy-mt3-7b',
    name: 'Hy-MT3-7B 翻译 (T4)',
    capability: 'llm' as const,
    model_name: 'tencent/Hy-MT3-7B',
    quantization: 'awq',
    accelerator: 'T4',
    idle_ttl_seconds: 300,
    max_daily_cu: 5.0,
  },
  {
    id: 'ep-sensenova-9b',
    name: 'SenseNova-Loop-9B (L4)',
    capability: 'llm' as const,
    model_name: 'sensenova/SenseNova-Loop-9B',
    quantization: 'awq',
    accelerator: 'L4',
    idle_ttl_seconds: 300,
    max_daily_cu: 8.0,
  },
  {
    id: 'ep-qwen4-35b-strata',
    name: 'Qwen4-35B-A3B Strata (L4)',
    capability: 'llm' as const,
    engine: 'strata' as const,
    model_name: 'strata-engine/Qwen4-35B-A3B-Strata',
    quantization: 'bf16',
    accelerator: 'L4',
    idle_ttl_seconds: 600,
    max_daily_cu: 10.0,
  },
  {
    id: 'ep-qwen38-27b',
    name: 'Qwen3.8-27B (L4)',
    capability: 'llm' as const,
    engine: 'auto' as const,
    model_name: 'Qwen/Qwen3.8-27B',
    quantization: 'awq',
    accelerator: 'L4',
    idle_ttl_seconds: 300,
    max_daily_cu: 10.0,
  },
  {
    id: 'ep-gpt-oss-120b',
    name: 'gpt-oss-120b (G4 96GB)',
    capability: 'llm' as const,
    engine: 'auto' as const,
    model_name: 'openai/gpt-oss-120b',
    quantization: 'awq',
    accelerator: 'G4',
    idle_ttl_seconds: 300,
    max_daily_cu: 12.0,
  },
];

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

  const presetsPagination = useClientPagination(ENDPOINT_PRESETS, 12, GRID_PAGE_SIZES);
  const endpointsPagination = useClientPagination(endpoints, 10, TABLE_PAGE_SIZES);

  return (
    <div className="space-y-5 animate-panel">
      {/* Create On-Demand Endpoint */}
      <Card className="p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline pb-3">
          <div className="flex items-center gap-2">
            <Lightning className="h-4 w-4 text-brand" weight="duotone" />
            <h2 className="text-[15px] font-semibold text-ink">
              {locale === 'zh'
                ? '创建 Scale-to-Zero 按需模型端点'
                : 'Create Scale-to-Zero Model Endpoint'}
            </h2>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            {presetsPagination.pageItems.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => {
                  setEpId(p.id);
                  setEpName(p.name);
                  setCapability(p.capability);
                  setEngine('engine' in p && p.engine ? p.engine : 'auto');
                  setModelName(p.model_name);
                  setQuantization(p.quantization);
                  setAccelerator(p.accelerator);
                  setIdleTtl(p.idle_ttl_seconds);
                  setMaxDailyCu(p.max_daily_cu);
                }}
                className="inline-flex items-center gap-1.5 rounded-full border border-hairline bg-canvas px-3 py-1.5 font-mono text-sm text-secondary hover:border-brand/50 hover:bg-brand-soft/60 hover:text-brand transition-all active:scale-[0.98] cursor-pointer"
              >
                <ModelBrandLogo logoKey={resolveLogoKeyForModelId(p.model_name)} size="xs" />
                <span>{p.name}</span>
              </button>
            ))}
          </div>
        </div>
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
                  placeholder="ep-bge-m3"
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
                  className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors"
                />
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
                  ? '点击上方预设按钮一键创建 Embedding、Rerank 或 Qwen 27B 端点，平时 0 CU 休眠，调用时自动按需拉起。'
                  : 'Click a preset above to create an Embedding, Rerank, or Qwen 27B Scale-to-Zero endpoint.'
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

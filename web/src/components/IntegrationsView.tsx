import {
  Bell,
  CaretDown,
  Check,
  Code,
  Copy,
  Key,
  PaperPlaneTilt,
  Plus,
  Trash,
  WarningCircle,
} from '@phosphor-icons/react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import React, { useState } from 'react';
import type { ApiClient, ModelEndpointRecord } from '../lib/api';
import type { Locale } from '../lib/i18n';
import { Pagination, TABLE_PAGE_SIZES, useClientPagination } from './ui/Pagination';
import { Badge, Button, Card, EmptyState } from './ui/primitives';

const ALL_SCOPES = [
  { id: 'endpoints:invoke', labelZh: '推理调用 (推荐外部项目)', labelEn: 'endpoints:invoke' },
  { id: 'jobs:read', labelZh: '任务只读', labelEn: 'jobs:read' },
  { id: 'jobs:write', labelZh: '提交任意脚本 (慎授)', labelEn: 'jobs:write (caution)' },
  { id: 'endpoints:manage', labelZh: '端点管理', labelEn: 'endpoints:manage' },
  { id: 'webhooks:manage', labelZh: 'Webhook 管理', labelEn: 'webhooks:manage' },
  { id: 'admin', labelZh: '全局管理员', labelEn: 'admin' },
];

const WEBHOOK_EVENTS = ['job.succeeded', 'job.failed', 'job.cancelled'];

interface IntegrationsViewProps {
  client: ApiClient;
  apiKey: string;
  locale: Locale;
  hasAdminScope: boolean;
  endpoints: ModelEndpointRecord[];
  onNotify: (tone: 'ok' | 'danger', msg: string) => void;
}

export const IntegrationsView: React.FC<IntegrationsViewProps> = ({
  client,
  apiKey,
  locale,
  hasAdminScope,
  endpoints,
  onNotify,
}) => {
  const qc = useQueryClient();

  // API Keys state
  const [keyName, setKeyName] = useState('linuxband-client');
  const [selectedScopes, setSelectedScopes] = useState<string[]>([
    'endpoints:invoke',
    'jobs:read',
  ]);
  const [createdKeyPlaintext, setCreatedKeyPlaintext] = useState<string | null>(null);
  const [creatingKey, setCreatingKey] = useState(false);

  // Webhooks state
  const [whName, setWhName] = useState('linuxband-hook');
  const [whUrl, setWhUrl] = useState('https://example.com/api/colab-webhook');
  const [whEvents, setWhEvents] = useState<string[]>(['job.succeeded', 'job.failed']);
  const [createdWhSecret, setCreatedWhSecret] = useState<string | null>(null);
  const [creatingWh, setCreatingWh] = useState(false);
  const [testingWhId, setTestingWhId] = useState<string | null>(null);

  // Code snippet generator state
  const [snippetTab, setSnippetTab] = useState<'curl' | 'python' | 'ts' | 'mcp'>('python');
  const [snippetEpId, setSnippetEpId] = useState<string>('');
  const [copiedSnippet, setCopiedSnippet] = useState(false);

  const keysQ = useQuery({
    queryKey: ['api-keys', apiKey],
    queryFn: () => client.listApiKeys(),
    enabled: Boolean(apiKey && hasAdminScope),
  });

  const webhooksQ = useQuery({
    queryKey: ['webhooks', apiKey],
    queryFn: () => client.listWebhooks(),
    enabled: Boolean(apiKey && hasAdminScope),
  });

  const keysPagination = useClientPagination(keysQ.data ?? [], 10, TABLE_PAGE_SIZES);
  const webhooksPagination = useClientPagination(webhooksQ.data ?? [], 10, TABLE_PAGE_SIZES);

  const origin =
    typeof window !== 'undefined' ? window.location.origin : 'http://127.0.0.1:8000';
  const activeEp = endpoints.find((e) => e.id === snippetEpId) ?? endpoints[0] ?? null;
  const epIdForCode = activeEp?.id ?? 'ep-embeddinggemma-2';
  const epCap = activeEp?.capability ?? 'embedding';

  const snippetCode = (() => {
    if (snippetTab === 'mcp') {
      return JSON.stringify(
        {
          mcpServers: {
            'colab-casa': {
              command: 'colab-casa',
              args: ['mcp', 'serve'],
              env: {
                COLAB_CASA_API_URL: origin,
                COLAB_CASA_API_KEY: '<YOUR_SCOPED_API_KEY>',
              },
            },
          },
        },
        null,
        2
      );
    }

    if (snippetTab === 'curl') {
      if (epCap === 'rerank') {
        return `curl -X POST "${origin}/api/v1/endpoints/${epIdForCode}/rerank" \\
  -H "Authorization: Bearer <YOUR_API_KEY>" \\
  -H "Content-Type: application/json" \\
  -d '{"query":"linux epoll","documents":["doc A","linux epoll guide"],"top_n":5}'`;
      }
      if (epCap === 'llm') {
        return `curl -X POST "${origin}/api/v1/endpoints/${epIdForCode}/chat/completions" \\
  -H "Authorization: Bearer <YOUR_API_KEY>" \\
  -H "Content-Type: application/json" \\
  -d '{"messages":[{"role":"user","content":"Summarize this Linux man page"}],"max_tokens":512}'`;
      }
      return `curl -X POST "${origin}/api/v1/endpoints/${epIdForCode}/embeddings" \\
  -H "Authorization: Bearer <YOUR_API_KEY>" \\
  -H "Content-Type: application/json" \\
  -d '{"input":["Linux kernel networking","systemd journalctl"]}'`;
    }

    if (snippetTab === 'python') {
      if (epCap === 'rerank') {
        return `import httpx

resp = httpx.post(
    "${origin}/api/v1/endpoints/${epIdForCode}/rerank",
    headers={"Authorization": "Bearer <YOUR_API_KEY>"},
    json={"query": "linux epoll", "documents": ["doc A", "linux epoll guide"], "top_n": 5},
    timeout=180.0,
)
print(resp.json()["results"])`;
      }
      if (epCap === 'llm') {
        return `from openai import OpenAI

client = OpenAI(
    base_url="${origin}/api/v1/endpoints/${epIdForCode}",
    api_key="<YOUR_API_KEY>",
)
resp = client.chat.completions.create(
    model="${activeEp?.model_name ?? 'Qwen/Qwen3.8-27B'}",
    messages=[{"role": "user", "content": "Explain Linux cgroups v2"}],
)
print(resp.choices[0].message.content)`;
      }
      return `from openai import OpenAI

client = OpenAI(
    base_url="${origin}/api/v1/endpoints/${epIdForCode}",
    api_key="<YOUR_API_KEY>",
)
resp = client.embeddings.create(
    model="${activeEp?.model_name ?? 'google/embeddinggemma-2'}",
    input=["Linux kernel networking", "systemd unit files"],
)
print(len(resp.data[0].embedding))`;
    }

    // TypeScript fetch
    const pathSuffix =
      epCap === 'rerank' ? 'rerank' : epCap === 'llm' ? 'chat/completions' : 'embeddings';
    const bodyObj =
      epCap === 'rerank'
        ? { query: 'linux epoll', documents: ['doc A', 'linux epoll guide'], top_n: 5 }
        : epCap === 'llm'
          ? { messages: [{ role: 'user', content: 'Explain cgroups v2' }], max_tokens: 512 }
          : { input: ['Linux kernel networking', 'systemd unit files'] };
    return `const resp = await fetch("${origin}/api/v1/endpoints/${epIdForCode}/${pathSuffix}", {
  method: "POST",
  headers: {
    "Authorization": "Bearer <YOUR_API_KEY>",
    "Content-Type": "application/json",
  },
  body: JSON.stringify(${JSON.stringify(bodyObj, null, 2)}),
});
const data = await resp.json();
console.log(data);`;
  })();

  return (
    <div className="space-y-5 animate-panel">
      {/* 1. Scoped API Keys */}
      <Card className="p-5 space-y-4">
        <div className="flex items-center justify-between border-b border-hairline pb-3">
          <div className="flex items-center gap-2">
            <Key className="h-4 w-4 text-brand" weight="duotone" />
            <h2 className="text-[15px] font-semibold text-ink">
              {locale === 'zh' ? '受限 API Key 管理' : 'Scoped API Keys'}
            </h2>
          </div>
          <Badge tone="neutral">Least Privilege</Badge>
        </div>

        {!hasAdminScope ? (
          <p className="text-sm text-muted">
            {locale === 'zh'
              ? '管理 API Key 需要 admin 作用域（请使用 .bootstrap_api_key 连接）。'
              : 'Managing API keys requires admin scope.'}
          </p>
        ) : (
          <>
            <form
              className="space-y-3"
              onSubmit={async (e) => {
                e.preventDefault();
                if (!keyName.trim() || selectedScopes.length === 0) return;
                setCreatingKey(true);
                try {
                  const res = await client.createApiKey(keyName.trim(), selectedScopes);
                  setCreatedKeyPlaintext(res.plaintext_key);
                  setKeyName('');
                  onNotify('ok', `API Key '${res.api_key.name}' created`);
                  await qc.invalidateQueries({ queryKey: ['api-keys'] });
                } catch (err) {
                  onNotify('danger', err instanceof Error ? err.message : String(err));
                } finally {
                  setCreatingKey(false);
                }
              }}
            >
              <div className="flex flex-col sm:flex-row gap-2.5">
                <input
                  value={keyName}
                  onChange={(e) => setKeyName(e.target.value)}
                  placeholder="Key name (e.g. linuxband-prod)"
                  className="h-10 flex-1 rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors"
                />
                <Button type="submit" variant="primary" disabled={creatingKey}>
                  <Plus className="h-3.5 w-3.5" />
                  {locale === 'zh' ? '签发受限 Key' : 'Issue Scoped Key'}
                </Button>
              </div>
              <div className="flex flex-wrap gap-2">
                {ALL_SCOPES.map((s) => {
                  const checked = selectedScopes.includes(s.id);
                  return (
                    <label
                      key={s.id}
                      className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-sm cursor-pointer ${
                        checked
                          ? 'border-brand bg-brand-soft text-ink'
                          : 'border-hairline bg-canvas text-muted'
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={(e) =>
                          setSelectedScopes((prev) =>
                            e.target.checked
                              ? [...prev, s.id]
                              : prev.filter((x) => x !== s.id)
                          )
                        }
                        className="accent-brand"
                      />
                      <span>{locale === 'zh' ? s.labelZh : s.labelEn}</span>
                    </label>
                  );
                })}
              </div>
              <p className="text-[13px] text-muted flex items-center gap-1.5">
                <WarningCircle className="h-3.5 w-3.5 text-warn shrink-0" />
                {locale === 'zh'
                  ? '安全建议：给外部站点/业务项目签发 Key 时仅勾选 endpoints:invoke（+ jobs:read），切勿随意授予可提交任意脚本的 jobs:write。'
                  : 'Security tip: Issue only endpoints:invoke (+ jobs:read) to external apps; avoid granting jobs:write unless arbitrary script execution is intended.'}
              </p>
            </form>

            {createdKeyPlaintext && (
              <div className="rounded-md border border-brand-border bg-brand-soft p-3 space-y-2 text-sm">
                <div className="font-semibold text-ink">
                  {locale === 'zh'
                    ? '新密钥仅展示这一次，请立即复制保存：'
                    : 'Plaintext key shown once — copy it now:'}
                </div>
                <div className="flex items-center gap-2">
                  <code className="flex-1 truncate rounded border border-hairline bg-surface px-2.5 py-1.5 font-mono text-sm text-ink">
                    {createdKeyPlaintext}
                  </code>
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => {
                      void navigator.clipboard?.writeText(createdKeyPlaintext);
                      onNotify('ok', 'API Key copied');
                    }}
                  >
                    <Copy className="h-3.5 w-3.5" />
                    {locale === 'zh' ? '复制' : 'Copy'}
                  </Button>
                </div>
              </div>
            )}

            <div className="overflow-hidden rounded-md border border-hairline bg-canvas">
              <div className="divide-y divide-hairline">
                {keysPagination.pageItems.map((k) => (
                  <div
                    key={k.id}
                    className="px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-sm"
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <span className="font-medium text-ink">{k.name}</span>
                        <span className="font-mono text-[13px] text-muted">{k.key_prefix}…</span>
                        {k.revoked_at && (
                          <Badge tone="danger" mono={false}>
                            {locale === 'zh' ? '已吊销' : 'Revoked'}
                          </Badge>
                        )}
                      </div>
                      <div className="mt-1 flex flex-wrap gap-1">
                        {k.scopes.map((sc) => (
                          <Badge key={sc} tone="neutral">
                            {sc}
                          </Badge>
                        ))}
                      </div>
                    </div>
                    {!k.revoked_at && (
                      <Button
                        variant="ghost"
                        size="sm"
                        className="text-danger"
                        onClick={async () => {
                          try {
                            await client.revokeApiKey(k.id);
                            onNotify('ok', `Revoked ${k.name}`);
                            await qc.invalidateQueries({ queryKey: ['api-keys'] });
                          } catch (err) {
                            onNotify('danger', err instanceof Error ? err.message : String(err));
                          }
                        }}
                      >
                        {locale === 'zh' ? '吊销' : 'Revoke'}
                      </Button>
                    )}
                  </div>
                ))}
              </div>
              <Pagination
                page={keysPagination.page}
                pageSize={keysPagination.pageSize}
                totalItems={keysPagination.totalItems}
                onPageChange={keysPagination.setPage}
                onPageSizeChange={keysPagination.setPageSize}
                pageSizeOptions={keysPagination.pageSizeOptions}
                locale={locale}
                variant="footer"
                compact
                testId="pagination-api-keys"
              />
            </div>
          </>
        )}
      </Card>

      {/* 2. Webhooks */}
      <Card className="p-5 space-y-4">
        <div className="flex items-center justify-between border-b border-hairline pb-3">
          <div className="flex items-center gap-2">
            <Bell className="h-4 w-4 text-brand" weight="duotone" />
            <h2 className="text-[15px] font-semibold text-ink">
              {locale === 'zh' ? 'Webhook 异步事件回调' : 'Webhook Event Callbacks'}
            </h2>
          </div>
          <Badge tone="neutral">HMAC-SHA256 · SSRF Guarded</Badge>
        </div>

        {!hasAdminScope ? (
          <p className="text-sm text-muted">
            {locale === 'zh'
              ? '管理 Webhook 需要 webhooks:manage 或 admin 作用域。'
              : 'Managing webhooks requires webhooks:manage or admin scope.'}
          </p>
        ) : (
          <>
            <form
              className="space-y-3"
              onSubmit={async (e) => {
                e.preventDefault();
                if (!whName.trim() || !whUrl.trim() || whEvents.length === 0) return;
                setCreatingWh(true);
                try {
                  const res = await client.createWebhook(
                    whName.trim(),
                    whUrl.trim(),
                    whEvents
                  );
                  setCreatedWhSecret(res.signing_secret);
                  onNotify('ok', `Webhook '${res.webhook.name}' created`);
                  await qc.invalidateQueries({ queryKey: ['webhooks'] });
                } catch (err) {
                  onNotify('danger', err instanceof Error ? err.message : String(err));
                } finally {
                  setCreatingWh(false);
                }
              }}
            >
              <div className="grid grid-cols-1 sm:grid-cols-12 gap-2.5">
                <input
                  value={whName}
                  onChange={(e) => setWhName(e.target.value)}
                  placeholder="Name"
                  className="h-10 sm:col-span-3 rounded-xl border border-hairline bg-canvas px-3 text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors"
                />
                <input
                  value={whUrl}
                  onChange={(e) => setWhUrl(e.target.value)}
                  placeholder="https://your-site.com/api/webhook"
                  className="h-10 sm:col-span-7 rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors"
                />
                <Button
                  type="submit"
                  variant="primary"
                  disabled={creatingWh}
                  className="sm:col-span-2"
                >
                  <Plus className="h-3.5 w-3.5" />
                  {locale === 'zh' ? '添加' : 'Add'}
                </Button>
              </div>
              <div className="flex flex-wrap gap-2">
                {WEBHOOK_EVENTS.map((ev) => {
                  const checked = whEvents.includes(ev);
                  return (
                    <label
                      key={ev}
                      className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 font-mono text-[13px] cursor-pointer ${
                        checked
                          ? 'border-brand bg-brand-soft text-ink'
                          : 'border-hairline bg-canvas text-muted'
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={(e) =>
                          setWhEvents((prev) =>
                            e.target.checked
                              ? [...prev, ev]
                              : prev.filter((x) => x !== ev)
                          )
                        }
                        className="accent-brand"
                      />
                      {ev}
                    </label>
                  );
                })}
              </div>
            </form>

            {createdWhSecret && (
              <div className="rounded-md border border-brand-border bg-brand-soft p-3 space-y-1.5 text-sm">
                <div className="font-semibold text-ink">
                  {locale === 'zh'
                    ? 'HMAC 签名密钥（仅展示一次，用于校验 X-ColabCasa-Signature）：'
                    : 'HMAC signing secret (shown once):'}
                </div>
                <div className="flex items-center gap-2">
                  <code className="flex-1 truncate rounded border border-hairline bg-surface px-2.5 py-1.5 font-mono text-sm text-ink">
                    {createdWhSecret}
                  </code>
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => {
                      void navigator.clipboard?.writeText(createdWhSecret);
                      onNotify('ok', 'Signing secret copied');
                    }}
                  >
                    <Copy className="h-3.5 w-3.5" />
                    {locale === 'zh' ? '复制' : 'Copy'}
                  </Button>
                </div>
              </div>
            )}

            {(webhooksQ.data ?? []).length === 0 ? (
              <EmptyState
                compact
                icon={<Bell className="h-4 w-4" />}
                title={locale === 'zh' ? '尚未配置 Webhook' : 'No Webhooks Configured'}
                description={
                  locale === 'zh'
                    ? '默认仅允许公网 HTTPS 回调（永久拦截 169.254 云元数据段）；如需回调本机或内网服务，请设置环境变量 COLAB_CASA_ALLOW_PRIVATE_WEBHOOKS=1。'
                    : 'Only public HTTPS callbacks are allowed by default (169.254 metadata always blocked). Set COLAB_CASA_ALLOW_PRIVATE_WEBHOOKS=1 for LAN/localhost callbacks.'
                }
              />
            ) : (
              <div className="overflow-hidden rounded-md border border-hairline bg-canvas">
                <div className="divide-y divide-hairline">
                  {webhooksPagination.pageItems.map((wh) => (
                    <div
                      key={wh.id}
                      className="px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-sm"
                    >
                      <div className="min-w-0">
                        <div className="font-medium text-ink">{wh.name}</div>
                        <div className="font-mono text-[13px] text-muted truncate">
                          {wh.url}
                        </div>
                      </div>
                      <div className="flex items-center gap-1.5">
                        <Button
                          variant="secondary"
                          size="sm"
                          disabled={testingWhId === wh.id}
                          onClick={async () => {
                            setTestingWhId(wh.id);
                            try {
                              const r = await client.testWebhook(wh.id);
                              onNotify(
                                r.status === 'delivered' ? 'ok' : 'danger',
                                `Webhook test: ${r.status} (HTTP ${r.http_status ?? 'N/A'}${r.error_class ? `, ${r.error_class}` : ''})`
                              );
                            } catch (err) {
                              onNotify(
                                'danger',
                                err instanceof Error ? err.message : String(err)
                              );
                            } finally {
                              setTestingWhId(null);
                            }
                          }}
                        >
                          <PaperPlaneTilt className="h-3.5 w-3.5" />
                          {locale === 'zh' ? '发送测试' : 'Test'}
                        </Button>
                        <Button
                          variant="ghost"
                          size="sm"
                          onClick={async () => {
                            try {
                              await client.deleteWebhook(wh.id);
                              onNotify('ok', `Deleted webhook ${wh.name}`);
                              await qc.invalidateQueries({ queryKey: ['webhooks'] });
                            } catch (err) {
                              onNotify(
                                'danger',
                                err instanceof Error ? err.message : String(err)
                              );
                            }
                          }}
                        >
                          <Trash className="h-3.5 w-3.5 text-danger" />
                        </Button>
                      </div>
                    </div>
                  ))}
                </div>
                <Pagination
                  page={webhooksPagination.page}
                  pageSize={webhooksPagination.pageSize}
                  totalItems={webhooksPagination.totalItems}
                  onPageChange={webhooksPagination.setPage}
                  onPageSizeChange={webhooksPagination.setPageSize}
                  pageSizeOptions={webhooksPagination.pageSizeOptions}
                  locale={locale}
                  variant="footer"
                  compact
                  testId="pagination-webhooks"
                />
              </div>
            )}
          </>
        )}
      </Card>

      {/* 3. Code Snippet Generator */}
      <Card className="p-5 space-y-3.5">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline pb-3">
          <div className="flex items-center gap-2">
            <Code className="h-4 w-4 text-brand" weight="duotone" />
            <h2 className="text-[15px] font-semibold text-ink">
              {locale === 'zh' ? '外部项目一键接入代码' : 'Integration Code Snippets'}
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {endpoints.length > 0 && snippetTab !== 'mcp' && (
              <div className="relative">
                <select
                  value={activeEp?.id ?? ''}
                  onChange={(e) => setSnippetEpId(e.target.value)}
                  className="h-9 appearance-none rounded-xl border border-hairline bg-canvas pl-2.5 pr-7 font-mono text-[13px] text-ink focus:border-brand focus:bg-surface focus:outline-none cursor-pointer"
                >
                  {endpoints.map((ep) => (
                    <option key={ep.id} value={ep.id}>
                      {ep.id} ({ep.capability})
                    </option>
                  ))}
                </select>
                <CaretDown className="pointer-events-none absolute right-2 top-1/2 h-3 w-3 -translate-y-1/2 text-muted" />
              </div>
            )}
            <div className="inline-flex rounded-xl border border-hairline bg-canvas p-0.5 text-sm">
              {(['python', 'ts', 'curl', 'mcp'] as const).map((tab) => (
                <button
                  key={tab}
                  type="button"
                  onClick={() => setSnippetTab(tab)}
                  className={`rounded-lg px-2.5 py-1 font-mono text-[13px] transition-colors cursor-pointer ${
                    snippetTab === tab
                      ? 'bg-brand text-white'
                      : 'text-muted hover:text-ink'
                  }`}
                >
                  {tab === 'ts' ? 'TypeScript' : tab === 'mcp' ? 'MCP JSON' : tab}
                </button>
              ))}
            </div>
            <Button
              variant="secondary"
              size="sm"
              onClick={() => {
                void navigator.clipboard?.writeText(snippetCode);
                setCopiedSnippet(true);
                window.setTimeout(() => setCopiedSnippet(false), 1800);
              }}
            >
              {copiedSnippet ? (
                <Check className="h-3.5 w-3.5 text-ok" />
              ) : (
                <Copy className="h-3.5 w-3.5" />
              )}
              {copiedSnippet
                ? locale === 'zh'
                  ? '已复制'
                  : 'Copied'
                : locale === 'zh'
                  ? '复制代码'
                  : 'Copy'}
            </Button>
          </div>
        </div>

        <pre className="overflow-x-auto rounded-md border border-hairline bg-canvas p-4 font-mono text-sm leading-relaxed text-ink">
          {snippetCode}
        </pre>
      </Card>
    </div>
  );
};

import {
  ArrowLeft,
  ArrowRight,
  Bell,
  CaretDown,
  Check,
  CheckCircle,
  Code,
  Copy,
  Key,
  PaperPlaneTilt,
  Plugs,
  Plus,
  ShieldCheck,
  TerminalWindow,
  Trash,
  WarningCircle,
} from '@phosphor-icons/react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import React, { useMemo, useState } from 'react';
import type { ApiClient, ModelEndpointRecord } from '../lib/api';
import type { Locale } from '../lib/i18n';
import {
  Pagination,
  TABLE_PAGE_SIZES,
  useClientPagination,
} from './ui/Pagination';
import { Badge, Button, Card, EmptyState } from './ui/primitives';

type IntegrationsTab = 'guide' | 'keys' | 'webhooks';
type GuideScenario = 'api' | 'mcp';
type GuideStep = 1 | 2 | 3;
type SnippetTab = 'python' | 'ts' | 'curl' | 'mcp';

const ALL_SCOPES = [
  {
    id: 'endpoints:invoke',
    labelZh: '推理调用（endpoints:invoke）',
    labelEn: 'endpoints:invoke',
    descZh: '仅可调用已配置的模型端点，不能改配置或跑任意脚本',
    descEn: 'Invoke configured model endpoints only (read-safe)',
  },
  {
    id: 'jobs:read',
    labelZh: '任务只读（jobs:read）',
    labelEn: 'jobs:read',
    descZh: '查看计算任务状态、日志与产物列表',
    descEn: 'Read job statuses, logs, and artifacts',
  },
  {
    id: 'templates:run',
    labelZh: '模板批处理（templates:run）',
    labelEn: 'templates:run',
    descZh: '上传声明数据文件并按预设模板执行（不能提交自定义脚本或取消他人任务）',
    descEn: 'Upload declared inputs and run preset templates only (no raw scripts)',
  },
  {
    id: 'jobs:write',
    labelZh: '自定义脚本与任务控制（jobs:write · 慎授）',
    labelEn: 'jobs:write (caution)',
    descZh: '允许提交自定义 Python 脚本与取消工作区任务',
    descEn: 'Submit arbitrary Python scripts and cancel workspace jobs',
  },
  {
    id: 'endpoints:manage',
    labelZh: '端点管理（endpoints:manage）',
    labelEn: 'endpoints:manage',
    descZh: '创建、唤醒、休眠与删除按需模型端点',
    descEn: 'Create, wake, sleep, and delete endpoints',
  },
  {
    id: 'webhooks:manage',
    labelZh: 'Webhook 管理（webhooks:manage）',
    labelEn: 'webhooks:manage',
    descZh: '配置与测试任务完成事件回调',
    descEn: 'Manage webhook subscriptions and test deliveries',
  },
  {
    id: 'admin',
    labelZh: '全局管理员（admin · 最高权限）',
    labelEn: 'admin (full access)',
    descZh: '拥有签发密钥、管理算力账号等全部管理权限',
    descEn: 'Full administrative control including keys & accounts',
  },
] as const;

const WEBHOOK_EVENTS = [
  { id: 'job.succeeded', zh: '任务成功 (job.succeeded)', en: 'job.succeeded' },
  { id: 'job.failed', zh: '任务失败 (job.failed)', en: 'job.failed' },
  { id: 'job.cancelled', zh: '任务取消 (job.cancelled)', en: 'job.cancelled' },
  {
    id: 'endpoint.state_changed',
    zh: '端点状态变更 (endpoint.state_changed)',
    en: 'endpoint.state_changed',
  },
] as const;

interface IntegrationsViewProps {
  client: ApiClient;
  sessionKey: string;
  locale: Locale;
  hasAdminScope: boolean;
  endpoints: ModelEndpointRecord[];
  onNotify: (tone: 'ok' | 'danger', msg: string) => void;
  onNavigate?: (target: 'endpoints') => void;
}

export const IntegrationsView: React.FC<IntegrationsViewProps> = ({
  client,
  sessionKey,
  locale,
  hasAdminScope,
  endpoints,
  onNotify,
  onNavigate,
}) => {
  const qc = useQueryClient();

  const [activeTab, setActiveTab] = useState<IntegrationsTab>('guide');

  // Guide wizard state
  const [guideStep, setGuideStep] = useState<GuideStep>(1);
  const [scenario, setScenario] = useState<GuideScenario>('api');
  const [keyName, setKeyName] = useState('my-app-client');
  const [selectedScopes, setSelectedScopes] = useState<string[]>([
    'endpoints:invoke',
  ]);
  const [customScopesOpen, setCustomScopesOpen] = useState(false);
  const [createdKeyPlaintext, setCreatedKeyPlaintext] = useState<string | null>(null);
  const [injectPlaintextInCode, setInjectPlaintextInCode] = useState(true);
  const [creatingKey, setCreatingKey] = useState(false);

  // Code snippet state
  const [snippetTab, setSnippetTab] = useState<SnippetTab>('python');
  const [snippetEpId, setSnippetEpId] = useState<string>('');
  const [copiedTag, setCopiedTag] = useState<string | null>(null);

  // Webhooks state
  const [whName, setWhName] = useState('');
  const [whUrl, setWhUrl] = useState('');
  const [whEvents, setWhEvents] = useState<string[]>(['job.succeeded', 'job.failed']);
  const [createdWhSecret, setCreatedWhSecret] = useState<string | null>(null);
  const [creatingWh, setCreatingWh] = useState(false);
  const [testingWhId, setTestingWhId] = useState<string | null>(null);
  const [revokingKeyIds, setRevokingKeyIds] = useState<Set<string>>(() => new Set());
  const [deletingWhIds, setDeletingWhIds] = useState<Set<string>>(() => new Set());

  const keysQ = useQuery({
    queryKey: ['api-keys', sessionKey],
    queryFn: () => client.listApiKeys(),
    enabled: Boolean(sessionKey && hasAdminScope),
  });

  const webhooksQ = useQuery({
    queryKey: ['webhooks', sessionKey],
    queryFn: () => client.listWebhooks(),
    enabled: Boolean(sessionKey && hasAdminScope),
  });

  const allKeys = keysQ.data ?? [];
  const allWebhooks = webhooksQ.data ?? [];
  const activeKeyCount = useMemo(
    () => allKeys.filter((k) => !k.revoked_at).length,
    [allKeys]
  );

  const keysPagination = useClientPagination(allKeys, 10, TABLE_PAGE_SIZES);
  const webhooksPagination = useClientPagination(allWebhooks, 10, TABLE_PAGE_SIZES);

  const origin =
    typeof window !== 'undefined' ? window.location.origin : 'http://127.0.0.1:8000';
  const activeEp = endpoints.find((e) => e.id === snippetEpId) ?? endpoints[0] ?? null;
  const epIdForCode = activeEp?.id ?? 'ep-bge-m3';
  const epCap = activeEp?.capability ?? 'embedding';

  const keyForSnippet =
    createdKeyPlaintext && injectPlaintextInCode
      ? createdKeyPlaintext
      : '<YOUR_SCOPED_API_KEY>';

  const copyText = (text: string, tag: string) => {
    void navigator.clipboard?.writeText(text);
    setCopiedTag(tag);
    window.setTimeout(() => {
      setCopiedTag((cur) => (cur === tag ? null : cur));
    }, 1800);
  };

  const pickScenario = (chosen: 'api' | 'mcp' | 'webhook') => {
    if (chosen === 'webhook') {
      setCreatedKeyPlaintext(null);
      setActiveTab('webhooks');
      return;
    }
    if (chosen !== scenario) {
      setCreatedKeyPlaintext(null);
    }
    setScenario(chosen);
    setCustomScopesOpen(false);
    if (chosen === 'api') {
      setKeyName('my-app-client');
      setSelectedScopes(['endpoints:invoke']);
      setSnippetTab('python');
    } else {
      setKeyName('ai-agent-mcp');
      setSelectedScopes(['endpoints:invoke', 'jobs:read', 'templates:run']);
      setSnippetTab('mcp');
    }
    setGuideStep(2);
  };

  const handleIssueKey = async (e: React.FormEvent, advanceToStep3: boolean) => {
    e.preventDefault();
    if (!keyName.trim() || selectedScopes.length === 0) return;
    setCreatingKey(true);
    try {
      const res = await client.createApiKey(keyName.trim(), selectedScopes);
      setCreatedKeyPlaintext(res.plaintext_key);
      setInjectPlaintextInCode(true);
      onNotify(
        'ok',
        locale === 'zh'
          ? `已签发专用密钥「${res.api_key.name}」，已自动回填至下方接入代码`
          : `Issued scoped key '${res.api_key.name}' and populated snippets below`
      );
      await qc.invalidateQueries({ queryKey: ['api-keys'] });
      if (advanceToStep3) {
        setGuideStep(3);
      }
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setCreatingKey(false);
    }
  };

  const snippetCode = useMemo(() => {
    if (snippetTab === 'mcp') {
      return JSON.stringify(
        {
          mcpServers: {
            'gpu-boats': {
              command: 'gpu-boats',
              args: ['mcp', 'serve'],
              env: {
                GPU_BOATS_URL: origin,
                GPU_BOATS_API_KEY: keyForSnippet,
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
  -H "Authorization: Bearer ${keyForSnippet}" \\
  -H "Content-Type: application/json" \\
  -d '{"query":"linux epoll","documents":["doc A","linux epoll guide"],"top_n":5}'`;
      }
      if (epCap === 'llm') {
        return `curl -X POST "${origin}/api/v1/endpoints/${epIdForCode}/chat/completions" \\
  -H "Authorization: Bearer ${keyForSnippet}" \\
  -H "Content-Type: application/json" \\
  -d '{"messages":[{"role":"user","content":"Summarize this Linux man page"}],"max_tokens":512}'`;
      }
      return `curl -X POST "${origin}/api/v1/endpoints/${epIdForCode}/embeddings" \\
  -H "Authorization: Bearer ${keyForSnippet}" \\
  -H "Content-Type: application/json" \\
  -d '{"input":["Linux kernel networking","systemd journalctl"]}'`;
    }

    if (snippetTab === 'python') {
      if (epCap === 'rerank') {
        return `import httpx

resp = httpx.post(
  "${origin}/api/v1/endpoints/${epIdForCode}/rerank",
  headers={"Authorization": "Bearer ${keyForSnippet}"},
  json={"query": "linux epoll", "documents": ["doc A", "linux epoll guide"], "top_n": 5},
  timeout=180.0,
)
print(resp.json()["results"])`;
      }
      if (epCap === 'llm') {
        return `from openai import OpenAI

client = OpenAI(
  base_url="${origin}/api/v1/endpoints/${epIdForCode}",
  api_key="${keyForSnippet}",
)
resp = client.chat.completions.create(
  model="${activeEp?.model_name ?? 'tencent/Hy-MT3-1.8B'}",
  messages=[{"role": "user", "content": "Translate to Chinese: Hello world"}],
  stream=True,
)
for chunk in resp:
  print(chunk.choices[0].delta.content or "", end="")`;
      }
      return `from openai import OpenAI

client = OpenAI(
  base_url="${origin}/api/v1/endpoints/${epIdForCode}",
  api_key="${keyForSnippet}",
)
resp = client.embeddings.create(
  model="${activeEp?.model_name ?? 'BAAI/bge-m3'}",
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
    "Authorization": "Bearer ${keyForSnippet}",
    "Content-Type": "application/json",
  },
  body: JSON.stringify(${JSON.stringify(bodyObj, null, 2)}),
});
const data = await resp.json();
console.log(data);`;
  }, [snippetTab, origin, keyForSnippet, epCap, epIdForCode, activeEp?.model_name]);

  return (
    <div className="space-y-5 animate-panel" data-testid="integrations-guided-root">
      {/* Top Editorial Header + Segmented View Switch */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="space-y-1 min-w-0">
          <h1 className="text-[22px] sm:text-[24px] font-semibold tracking-tight text-ink">
            {activeTab === 'guide'
              ? locale === 'zh'
                ? '把 GPU.Boats 接入你的项目或 AI 助手'
                : 'Connect Your Apps & AI Agents'
              : activeTab === 'keys'
                ? locale === 'zh'
                  ? '受限 API 密钥管理'
                  : 'Scoped API Keys'
                : locale === 'zh'
                  ? 'Webhook 异步回调'
                  : 'Webhook Event Callbacks'}
          </h1>
          <p className="text-sm text-muted">
            {activeTab === 'guide'
              ? locale === 'zh'
                ? '按三步选好接入场景、签发最小权限专用密钥、一键复制可运行代码，绝不暴露管理员主密钥'
                : 'Pick your target, mint a least-privilege key, and copy ready-to-run snippets'
              : activeTab === 'keys'
                ? locale === 'zh'
                  ? '为每个外部站点或 AI 助手签发独立受限密钥，随时一键吊销互不影响'
                  : 'Issue isolated least-privilege keys per app or agent, revocable anytime'
                : locale === 'zh'
                  ? '当长时间 GPU 批量任务完成、失败或取消时，自动向你的服务端推送 HMAC-SHA256 签名通知'
                  : 'Receive HMAC-SHA256 signed HTTP notifications when batch GPU jobs finish'}
          </p>
        </div>

        <div
          className="inline-flex items-center gap-1 rounded-2xl border border-hairline bg-surface p-1 shadow-xs"
          role="tablist"
          aria-label={locale === 'zh' ? '接入集成视图切换' : 'Integrations view switch'}
        >
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'guide'}
            data-testid="int-tab-guide"
            onClick={() => setActiveTab('guide')}
            className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-sm font-medium transition-all cursor-pointer ${
              activeTab === 'guide'
                ? 'bg-brand-soft text-brand shadow-xs'
                : 'text-muted hover:text-ink'
            }`}
          >
            <span>{locale === 'zh' ? '快速接入向导' : 'Quick Connect'}</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'keys'}
            data-testid="int-tab-keys"
            onClick={() => setActiveTab('keys')}
            className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-sm font-medium transition-all cursor-pointer ${
              activeTab === 'keys'
                ? 'bg-brand-soft text-brand shadow-xs'
                : 'text-muted hover:text-ink'
            }`}
          >
            <span>{locale === 'zh' ? '密钥管理' : 'API Keys'}</span>
            <span
              className={`inline-flex h-5 min-w-5 items-center justify-center rounded-full px-1.5 font-mono text-xs tabular ${
                activeTab === 'keys' ? 'bg-brand text-white' : 'bg-subtle text-secondary'
              }`}
            >
              {activeKeyCount}
            </span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'webhooks'}
            data-testid="int-tab-webhooks"
            onClick={() => setActiveTab('webhooks')}
            className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-sm font-medium transition-all cursor-pointer ${
              activeTab === 'webhooks'
                ? 'bg-brand-soft text-brand shadow-xs'
                : 'text-muted hover:text-ink'
            }`}
          >
            <span>{locale === 'zh' ? 'Webhook' : 'Webhooks'}</span>
            <span
              className={`inline-flex h-5 min-w-5 items-center justify-center rounded-full px-1.5 font-mono text-xs tabular ${
                activeTab === 'webhooks' ? 'bg-brand text-white' : 'bg-subtle text-secondary'
              }`}
            >
              {allWebhooks.length}
            </span>
          </button>
        </div>
      </div>

      {/* =====================================================================
          TAB 1: 3-STEP GUIDED QUICK CONNECT WIZARD
         ===================================================================== */}
      {activeTab === 'guide' && (
        <div className="space-y-4 animate-panel" data-testid="int-guide-panel">
          {/* Horizontal 3-Step Indicator */}
          <div className="flex flex-wrap items-center gap-2 sm:gap-3">
            {(
              [
                { n: 1 as const, zh: '选接入目标', en: 'Choose Target' },
                { n: 2 as const, zh: '签发专用密钥', en: 'Issue Scoped Key' },
                { n: 3 as const, zh: '复制即用代码', en: 'Copy & Run' },
              ] as const
            ).map((s, idx) => {
              const active = guideStep === s.n;
              const done = guideStep > s.n;
              return (
                <React.Fragment key={s.n}>
                  <button
                    type="button"
                    onClick={() => setGuideStep(s.n)}
                    className={`inline-flex items-center gap-2 rounded-full border px-3.5 py-1.5 text-[13px] transition-colors cursor-pointer ${
                      active
                        ? 'border-brand-border bg-brand-soft font-semibold text-brand'
                        : done
                          ? 'border-ok/30 bg-ok-soft text-ok font-medium'
                          : 'border-hairline bg-surface text-muted hover:border-brand-border hover:text-ink'
                    }`}
                  >
                    <span
                      className={`flex h-5 w-5 items-center justify-center rounded-full font-mono text-xs ${
                        active
                          ? 'bg-brand text-white'
                          : done
                            ? 'bg-ok text-white'
                            : 'bg-subtle text-muted'
                      }`}
                    >
                      {done ? <Check className="h-3 w-3" weight="bold" /> : s.n}
                    </span>
                    <span>{locale === 'zh' ? s.zh : s.en}</span>
                  </button>
                  {idx < 2 && <span className="hidden sm:block h-px w-6 bg-hairline" />}
                </React.Fragment>
              );
            })}
          </div>

          {/* ---------- STEP 1: CHOOSE SCENARIO ---------- */}
          {guideStep === 1 && (
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4" data-testid="int-step1-scenarios">
              {/* Scenario 1: External Website / Backend App */}
              <button
                type="button"
                data-scenario-card="api"
                onClick={() => pickScenario('api')}
                className="group flex flex-col justify-between rounded-2xl border border-hairline bg-surface p-5 text-left shadow-stage transition-all hover:border-brand-border active:scale-[0.99] cursor-pointer"
              >
                <div className="space-y-3">
                  <div className="flex items-center justify-between gap-2">
                    <span className="inline-flex h-10 w-10 items-center justify-center rounded-xl border border-brand-border bg-brand-soft text-brand">
                      <Code className="h-5 w-5" weight="duotone" />
                    </span>
                    <Badge tone="brand" mono={false}>
                      {locale === 'zh' ? '最常用' : 'Most Popular'}
                    </Badge>
                  </div>
                  <div>
                    <h2 className="text-base font-semibold text-ink">
                      {locale === 'zh' ? '外部网站 / 后端项目调用' : 'External Web App / Backend'}
                    </h2>
                    <p className="mt-1.5 text-[13.5px] leading-relaxed text-secondary">
                      {locale === 'zh'
                        ? '让你的独立站、Python/Node 服务、Dify 或 RAG 知识库，用标准 OpenAI / Cohere SDK 调用你的按需模型端点。'
                        : 'Call your Scale-to-Zero endpoints from websites, Python/Node backends, or Dify using OpenAI / Cohere SDKs.'}
                    </p>
                  </div>
                  <div className="rounded-xl bg-canvas px-3 py-2 text-xs text-muted">
                    {locale === 'zh'
                      ? '自动推荐最小权限：仅端点推理调用（endpoints:invoke）'
                      : 'Recommended minimal scope: endpoints:invoke only'}
                  </div>
                </div>
                <div className="mt-4 pt-3.5 border-t border-hairline flex items-center justify-between text-[13px] font-medium text-brand">
                  <span>{locale === 'zh' ? '生成 API 密钥与代码' : 'Generate Key & Code'}</span>
                  <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-0.5" />
                </div>
              </button>

              {/* Scenario 2: AI Coding Harness (MCP) */}
              <button
                type="button"
                data-scenario-card="mcp"
                onClick={() => pickScenario('mcp')}
                className="group flex flex-col justify-between rounded-2xl border border-hairline bg-surface p-5 text-left shadow-stage transition-all hover:border-brand-border active:scale-[0.99] cursor-pointer"
              >
                <div className="space-y-3">
                  <div className="flex items-center justify-between gap-2">
                    <span className="inline-flex h-10 w-10 items-center justify-center rounded-xl border border-ok/25 bg-ok-soft text-ok">
                      <TerminalWindow className="h-5 w-5" weight="duotone" />
                    </span>
                    <Badge tone="ok" mono={false}>
                      MCP Native
                    </Badge>
                  </div>
                  <div>
                    <h2 className="text-base font-semibold text-ink">
                      {locale === 'zh' ? 'AI 编程助手接入（MCP）' : 'AI Coding Harness (MCP)'}
                    </h2>
                    <p className="mt-1.5 text-[13.5px] leading-relaxed text-secondary">
                      {locale === 'zh'
                        ? '把 GPU.Boats 接入 Antigravity、Claude Code、Codex 等 AI 工具，让 Agent 直接帮你查余额、跑 GPU 任务和拿结果。'
                        : 'Connect Antigravity, Claude Code, or Codex via stdio MCP to run GPU tasks and inspect CU budgets.'}
                    </p>
                  </div>
                  <div className="rounded-xl bg-canvas px-3 py-2 text-xs text-muted">
                    {locale === 'zh'
                      ? '自动生成标准 mcpServers JSON 配置'
                      : 'Generates ready-to-paste mcpServers JSON'}
                  </div>
                </div>
                <div className="mt-4 pt-3.5 border-t border-hairline flex items-center justify-between text-[13px] font-medium text-brand">
                  <span>{locale === 'zh' ? '生成 MCP 配置与密钥' : 'Generate MCP Config'}</span>
                  <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-0.5" />
                </div>
              </button>

              {/* Scenario 3: Async Webhook */}
              <button
                type="button"
                data-scenario-card="webhook"
                onClick={() => pickScenario('webhook')}
                className="group flex flex-col justify-between rounded-2xl border border-hairline bg-surface p-5 text-left shadow-stage transition-all hover:border-brand-border active:scale-[0.99] cursor-pointer"
              >
                <div className="space-y-3">
                  <div className="flex items-center justify-between gap-2">
                    <span className="inline-flex h-10 w-10 items-center justify-center rounded-xl border border-hairline bg-subtle text-secondary">
                      <Bell className="h-5 w-5" weight="duotone" />
                    </span>
                    <Badge tone="neutral" mono={false}>
                      HMAC-SHA256
                    </Badge>
                  </div>
                  <div>
                    <h2 className="text-base font-semibold text-ink">
                      {locale === 'zh' ? '长任务完成通知（Webhook）' : 'Batch Job Webhooks'}
                    </h2>
                    <p className="mt-1.5 text-[13.5px] leading-relaxed text-secondary">
                      {locale === 'zh'
                        ? '批量向量化、多语言翻译或音频转录动辄跑十几分钟，配好 Webhook 后任务结束自动回调通知你的系统。'
                        : 'Get signed HTTP callbacks automatically when long batch embedding or transcription jobs finish.'}
                    </p>
                  </div>
                  <div className="rounded-xl bg-canvas px-3 py-2 text-xs text-muted">
                    {locale === 'zh'
                      ? `当前已配置 ${allWebhooks.length} 条回调订阅`
                      : `${allWebhooks.length} webhook(s) configured`}
                  </div>
                </div>
                <div className="mt-4 pt-3.5 border-t border-hairline flex items-center justify-between text-[13px] font-medium text-brand">
                  <span>{locale === 'zh' ? '去配置 Webhook 回调' : 'Configure Webhooks'}</span>
                  <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-0.5" />
                </div>
              </button>
            </div>
          )}

          {/* ---------- STEP 2: ISSUE SCOPED KEY ---------- */}
          {guideStep === 2 && (
            <div
              className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start"
              data-testid="int-step2-key"
            >
              <Card className="lg:col-span-7 p-6 space-y-5">
                <div className="flex items-center justify-between gap-3 border-b border-hairline pb-4">
                  <div className="flex items-center gap-2.5">
                    <Key className="h-5 w-5 text-brand" weight="duotone" />
                    <div>
                      <h2 className="text-[15px] font-semibold text-ink">
                        {scenario === 'api'
                          ? locale === 'zh'
                            ? '为你的外部项目签发专用受限密钥'
                            : 'Issue a Scoped Key for Your App'
                          : locale === 'zh'
                            ? '为 AI 编程助手（MCP）签发专用密钥'
                            : 'Issue a Dedicated Key for MCP Agent'}
                      </h2>
                      <p className="text-xs text-muted mt-0.5">
                        {locale === 'zh'
                          ? '已按场景自动勾选安全最小权限，签发后会自动填入下一步代码'
                          : 'Least-privilege scopes preselected; key auto-fills Step 3 snippets'}
                      </p>
                    </div>
                  </div>
                  <Button variant="ghost" size="sm" onClick={() => setGuideStep(1)}>
                    <ArrowLeft className="h-3.5 w-3.5" />
                    {locale === 'zh' ? '换场景' : 'Back'}
                  </Button>
                </div>

                {!hasAdminScope ? (
                  <div className="space-y-3">
                    <p className="text-sm text-secondary">
                      {locale === 'zh'
                        ? '签发新密钥需要 admin 作用域（请使用 .bootstrap_api_key 连接）。如果你已有受限密钥，可直接跳到第 3 步复制代码模板。'
                        : 'Issuing keys requires admin scope. If you already have a key, skip to Step 3.'}
                    </p>
                    <Button variant="primary" onClick={() => setGuideStep(3)}>
                      {locale === 'zh' ? '直接看第 3 步接入代码 →' : 'Skip to Step 3 Code →'}
                    </Button>
                  </div>
                ) : (
                  <form
                    className="space-y-4"
                    onSubmit={(e) => void handleIssueKey(e, true)}
                  >
                    <label className="block space-y-1.5">
                      <span className="text-sm font-medium text-ink">
                        {locale === 'zh'
                          ? '1. 给这把密钥起个名字（写清楚给哪个项目用）'
                          : '1. Key Name (which app or agent uses it)'}
                      </span>
                      <input
                        data-testid="int-key-name-input"
                        value={keyName}
                        onChange={(e) => setKeyName(e.target.value)}
                        placeholder={scenario === 'api' ? 'my-docs-site' : 'claude-code-mcp'}
                        className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors"
                      />
                    </label>

                    <div className="space-y-2">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-sm font-medium text-ink">
                          {locale === 'zh' ? '2. 已预配的安全权限' : '2. Preselected Scopes'}
                        </span>
                        <button
                          type="button"
                          onClick={() => setCustomScopesOpen((o) => !o)}
                          className="inline-flex items-center gap-1 text-xs text-muted hover:text-ink cursor-pointer"
                        >
                          <span>
                            {locale === 'zh' ? '自定义权限范围' : 'Customize scopes'}
                          </span>
                          <CaretDown
                            className={`h-3.5 w-3.5 transition-transform ${
                              customScopesOpen ? 'rotate-180' : ''
                            }`}
                          />
                        </button>
                      </div>

                      <div className="flex flex-wrap gap-1.5">
                        {selectedScopes.map((sc) => (
                          <Badge key={sc} tone="brand">
                            {sc}
                          </Badge>
                        ))}
                      </div>

                      {customScopesOpen && (
                        <div className="mt-2 rounded-xl border border-hairline bg-canvas p-3 space-y-2 animate-panel">
                          {ALL_SCOPES.map((s) => {
                            const checked = selectedScopes.includes(s.id);
                            return (
                              <label
                                key={s.id}
                                className="flex items-start gap-2.5 rounded-lg px-2 py-1.5 hover:bg-surface cursor-pointer"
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
                                  className="mt-1 accent-brand"
                                />
                                <div className="min-w-0">
                                  <div className="text-[13px] font-medium text-ink">
                                    {locale === 'zh' ? s.labelZh : s.labelEn}
                                  </div>
                                  <div className="text-xs text-muted">
                                    {locale === 'zh' ? s.descZh : s.descEn}
                                  </div>
                                </div>
                              </label>
                            );
                          })}
                        </div>
                      )}
                    </div>

                    <div className="pt-2 flex flex-wrap items-center justify-between gap-3">
                      <button
                        type="button"
                        onClick={() => setGuideStep(3)}
                        className="text-[13px] text-muted hover:text-ink underline-offset-4 hover:underline cursor-pointer"
                      >
                        {locale === 'zh'
                          ? '已有密钥？跳过签发，直接看代码 →'
                          : 'Already have a key? Skip to code →'}
                      </button>
                      <Button
                        type="submit"
                        variant="primary"
                        data-testid="int-issue-key-submit"
                        disabled={creatingKey || !keyName.trim() || selectedScopes.length === 0}
                      >
                        <Plus className="h-4 w-4" />
                        <span>
                          {creatingKey
                            ? locale === 'zh'
                              ? '签发中…'
                              : 'Issuing…'
                            : locale === 'zh'
                              ? '签发密钥并生成代码'
                              : 'Issue Key & View Code'}
                        </span>
                        <ArrowRight className="h-4 w-4" />
                      </Button>
                    </div>
                  </form>
                )}
              </Card>

              {/* Right: Least-Privilege Security Explainer */}
              <Card className="lg:col-span-5 p-5 space-y-3.5 bg-ok-soft/35 border-ok/25">
                <div className="inline-flex items-center gap-1.5 rounded-full border border-ok/30 bg-surface px-3 py-1 text-xs font-medium text-ok">
                  <ShieldCheck className="h-3.5 w-3.5" weight="fill" />
                  <span>
                    {locale === 'zh' ? '为什么不直接用主密钥？' : 'Why Use Scoped Keys?'}
                  </span>
                </div>
                <ul className="space-y-2.5 text-[13.5px] leading-relaxed text-secondary">
                  <li className="flex items-start gap-2">
                    <CheckCircle className="h-4 w-4 text-ok shrink-0 mt-0.5" weight="fill" />
                    <span>
                      {locale === 'zh'
                        ? '外部网站仅需 endpoints:invoke 即可调用模型推理，即便网站环境变量泄露，也无法提交任意 Python 脚本或删账号。'
                        : 'External apps only need endpoints:invoke—leaked keys cannot run arbitrary scripts or alter accounts.'}
                    </span>
                  </li>
                  <li className="flex items-start gap-2">
                    <CheckCircle className="h-4 w-4 text-ok shrink-0 mt-0.5" weight="fill" />
                    <span>
                      {locale === 'zh'
                        ? '每个业务站点发一把独立密钥，随时可在「密钥管理」里单点吊销，不影响其他服务。'
                        : 'Issue one key per app so you can revoke any single client instantly without downtime.'}
                    </span>
                  </li>
                  <li className="flex items-start gap-2">
                    <WarningCircle className="h-4 w-4 text-warn shrink-0 mt-0.5" weight="fill" />
                    <span>
                      {locale === 'zh'
                        ? '仅在信任的本机 AI 编程助手（MCP）里才建议授予 jobs:write。'
                        : 'Only grant jobs:write to trusted local coding agents (MCP).'}
                    </span>
                  </li>
                </ul>
              </Card>
            </div>
          )}

          {/* ---------- STEP 3: COPY READY-TO-RUN CODE / MCP ---------- */}
          {guideStep === 3 && (
            <div className="space-y-4 animate-panel" data-testid="int-step3-code">
              {/* Newly issued key banner */}
              {createdKeyPlaintext && (
                <Card className="p-4 border-brand-border bg-brand-soft/60 space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2 text-sm font-semibold text-ink">
                      <CheckCircle className="h-4 w-4 text-ok shrink-0" weight="fill" />
                      <span>
                        {locale === 'zh'
                          ? '新专用密钥已签发并自动回填到下方代码（明文仅本次可见，请妥善保存）：'
                          : 'Scoped key issued and auto-filled below (shown once — save it now):'}
                      </span>
                    </div>
                    <label className="inline-flex items-center gap-1.5 text-xs text-secondary cursor-pointer">
                      <input
                        type="checkbox"
                        checked={injectPlaintextInCode}
                        onChange={(e) => setInjectPlaintextInCode(e.target.checked)}
                        className="accent-brand"
                      />
                      <span>
                        {locale === 'zh' ? '在代码中显示明文 Key' : 'Embed plaintext in code'}
                      </span>
                    </label>
                  </div>
                  <div className="flex items-center gap-2">
                    <code className="flex-1 truncate rounded-xl border border-hairline bg-surface px-3 py-2 font-mono text-xs text-ink">
                      {createdKeyPlaintext}
                    </code>
                    <Button
                      variant="secondary"
                      size="sm"
                      onClick={() => copyText(createdKeyPlaintext, 'new-key')}
                    >
                      {copiedTag === 'new-key' ? (
                        <Check className="h-3.5 w-3.5 text-ok" />
                      ) : (
                        <Copy className="h-3.5 w-3.5" />
                      )}
                      {copiedTag === 'new-key'
                        ? locale === 'zh'
                          ? '已复制'
                          : 'Copied'
                        : locale === 'zh'
                          ? '复制密钥'
                          : 'Copy Key'}
                    </Button>
                  </div>
                </Card>
              )}

              {/* Code & Endpoint Selector Stage */}
              <Card className="p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline pb-3.5">
                  <div className="flex items-center gap-2">
                    <Plugs className="h-4 w-4 text-brand" weight="duotone" />
                    <h2 className="text-[15px] font-semibold text-ink">
                      {snippetTab === 'mcp'
                        ? locale === 'zh'
                          ? 'MCP Server 配置文件（Antigravity / Claude Code / Codex）'
                          : 'MCP Server Configuration'
                        : locale === 'zh'
                          ? '复制即用接入代码'
                          : 'Ready-to-Run Integration Code'}
                    </h2>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    {snippetTab !== 'mcp' && endpoints.length > 0 && (
                      <div className="relative">
                        <select
                          value={activeEp?.id ?? ''}
                          onChange={(e) => setSnippetEpId(e.target.value)}
                          aria-label={locale === 'zh' ? '选择目标端点' : 'Target endpoint'}
                          className="h-9 appearance-none rounded-xl border border-hairline bg-canvas pl-3 pr-7 font-mono text-[13px] text-ink focus:border-brand focus:bg-surface focus:outline-none cursor-pointer"
                        >
                          {endpoints.map((ep) => (
                            <option key={ep.id} value={ep.id}>
                              {ep.id} ({ep.capability})
                            </option>
                          ))}
                        </select>
                        <CaretDown className="pointer-events-none absolute right-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                      </div>
                    )}

                    <div className="inline-flex rounded-xl border border-hairline bg-canvas p-0.5">
                      {(
                        [
                          { id: 'python', label: 'Python' },
                          { id: 'ts', label: 'TypeScript' },
                          { id: 'curl', label: 'cURL' },
                          { id: 'mcp', label: 'MCP JSON' },
                        ] as const
                      ).map((tab) => (
                        <button
                          key={tab.id}
                          type="button"
                          onClick={() => setSnippetTab(tab.id)}
                          className={`rounded-lg px-2.5 py-1 font-mono text-xs transition-colors cursor-pointer ${
                            snippetTab === tab.id
                              ? 'bg-surface text-brand font-semibold shadow-xs'
                              : 'text-muted hover:text-ink'
                          }`}
                        >
                          {tab.label}
                        </button>
                      ))}
                    </div>

                    <Button
                      variant="primary"
                      size="sm"
                      onClick={() => copyText(snippetCode, 'snippet')}
                    >
                      {copiedTag === 'snippet' ? (
                        <Check className="h-3.5 w-3.5" />
                      ) : (
                        <Copy className="h-3.5 w-3.5" />
                      )}
                      {copiedTag === 'snippet'
                        ? locale === 'zh'
                          ? '已复制'
                          : 'Copied'
                        : locale === 'zh'
                          ? '复制代码'
                          : 'Copy Code'}
                    </Button>
                  </div>
                </div>

                {snippetTab !== 'mcp' && endpoints.length === 0 && (
                  <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-hairline bg-canvas px-4 py-2.5 text-[13px] text-secondary">
                    <span>
                      {locale === 'zh'
                        ? '当前还没有创建按需模型端点，下方代码先以示例路径 ep-embeddinggemma-2 展示。'
                        : 'No endpoints created yet; showing example slug ep-embeddinggemma-2 below.'}
                    </span>
                    {onNavigate && (
                      <Button
                        variant="secondary"
                        size="sm"
                        onClick={() => onNavigate('endpoints')}
                      >
                        {locale === 'zh' ? '去创建第一个端点 →' : 'Create Endpoint →'}
                      </Button>
                    )}
                  </div>
                )}

                <pre
                  data-testid="int-snippet-code"
                  className="overflow-x-auto rounded-xl border border-hairline bg-canvas p-4 font-mono text-[13px] leading-relaxed text-ink"
                >
                  {snippetCode}
                </pre>

                <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-xs text-muted">
                  <span>
                    {snippetTab === 'mcp'
                      ? locale === 'zh'
                        ? '将以上 JSON 放入你的 AI 编程工具的 MCP 配置文件，重启后即可使用 run_template / list_accounts / get_job_status 等最小权限工具（如需 submit_job 自定义脚本，请自定义勾选 jobs:write）。'
                        : 'Paste this into your AI harness MCP config and restart to use run_template / list_accounts / get_job_status (add jobs:write for custom submit_job scripts).'
                      : locale === 'zh'
                        ? '端点休眠时（0 CU）首次请求会自动唤醒 GPU，请确保客户端超时不少于 90 秒。'
                        : 'First request auto-wakes sleeping endpoints (0 CU); keep HTTP timeout >= 90s.'}
                  </span>
                  <Button variant="ghost" size="sm" onClick={() => setGuideStep(1)}>
                    <ArrowLeft className="h-3.5 w-3.5" />
                    {locale === 'zh' ? '重新选择场景' : 'Start Over'}
                  </Button>
                </div>
              </Card>
            </div>
          )}
        </div>
      )}

      {/* =====================================================================
          TAB 2: SCOPED API KEYS LEDGER
         ===================================================================== */}
      {activeTab === 'keys' && (
        <div className="space-y-4 animate-panel" data-testid="int-keys-panel">
          <Card className="overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline px-5 py-3.5">
              <div className="flex items-center gap-2 text-sm">
                <span className="font-semibold text-ink">
                  {locale === 'zh'
                    ? `共 ${allKeys.length} 把受限密钥`
                    : `${allKeys.length} Scoped Keys`}
                </span>
                <span className="text-muted">·</span>
                <span className="text-[13px] text-ok font-medium">
                  {activeKeyCount} {locale === 'zh' ? '把生效中' : 'active'}
                </span>
              </div>
              <Button
                variant="primary"
                size="sm"
                onClick={() => {
                  setActiveTab('guide');
                  setGuideStep(2);
                }}
              >
                <Plus className="h-3.5 w-3.5" />
                {locale === 'zh' ? '签发新密钥' : 'Issue New Key'}
              </Button>
            </div>

            {!hasAdminScope ? (
              <div className="p-6 text-sm text-muted">
                {locale === 'zh'
                  ? '查看或吊销 API 密钥需要 admin 作用域（请使用 .bootstrap_api_key 连接）。'
                  : 'Viewing or revoking API keys requires admin scope.'}
              </div>
            ) : allKeys.length === 0 ? (
              <EmptyState
                compact
                icon={<Key className="h-5 w-5 text-brand" weight="duotone" />}
                title={locale === 'zh' ? '还没有签发受限密钥' : 'No Scoped Keys Yet'}
                description={
                  locale === 'zh'
                    ? '通过「快速接入向导」为你的外部站点或 AI 助手签发最小权限专用密钥。'
                    : 'Use Quick Connect to mint least-privilege keys for your apps or AI agents.'
                }
                action={
                  <Button
                    variant="primary"
                    onClick={() => {
                      setActiveTab('guide');
                      setGuideStep(1);
                    }}
                  >
                    <Plus className="h-4 w-4" />
                    {locale === 'zh' ? '去快速接入向导签发' : 'Open Quick Connect'}
                  </Button>
                }
              />
            ) : (
              <>
                <div className="divide-y divide-hairline">
                  {keysPagination.pageItems.map((k) => (
                    <div
                      key={k.id}
                      data-apikey-row={k.name}
                      className="px-5 py-3.5 flex flex-wrap items-center justify-between gap-3 text-sm"
                    >
                      <div className="min-w-0 space-y-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="font-semibold text-ink">{k.name}</span>
                          <span className="font-mono text-xs text-muted">{k.key_prefix}…</span>
                          {k.revoked_at ? (
                            <Badge tone="danger" mono={false}>
                              {locale === 'zh' ? '已吊销' : 'Revoked'}
                            </Badge>
                          ) : (
                            <Badge tone="ok" mono={false}>
                              {locale === 'zh' ? '生效中' : 'Active'}
                            </Badge>
                          )}
                        </div>
                        <div className="flex flex-wrap gap-1.5">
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
                          disabled={revokingKeyIds.has(k.id)}
                          onClick={async () => {
                            setRevokingKeyIds((prev) => {
                              const next = new Set(prev);
                              next.add(k.id);
                              return next;
                            });
                            try {
                              await client.revokeApiKey(k.id);
                              onNotify(
                                'ok',
                                locale === 'zh' ? `已吊销密钥 ${k.name}` : `Revoked ${k.name}`
                              );
                              await qc.invalidateQueries({ queryKey: ['api-keys'] });
                            } catch (err) {
                              onNotify(
                                'danger',
                                err instanceof Error ? err.message : String(err)
                              );
                            } finally {
                              setRevokingKeyIds((prev) => {
                                const next = new Set(prev);
                                next.delete(k.id);
                                return next;
                              });
                            }
                          }}
                        >
                          {locale === 'zh' ? '吊销密钥' : 'Revoke'}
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
              </>
            )}
          </Card>
        </div>
      )}

      {/* =====================================================================
          TAB 3: WEBHOOK EVENT CALLBACKS
         ===================================================================== */}
      {activeTab === 'webhooks' && (
        <div className="space-y-4 animate-panel" data-testid="int-webhooks-panel">
          {/* Plain-Language Explainer Strip */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            <div className="rounded-xl border border-hairline bg-surface px-4 py-3 text-xs space-y-1">
              <div className="font-semibold text-ink">
                {locale === 'zh' ? '① 什么时候触发？' : '① When does it fire?'}
              </div>
              <p className="text-muted leading-relaxed">
                {locale === 'zh'
                  ? '长耗时批量任务（成功 / 失败 / 取消）结束瞬间自动推送 JSON，不必轮询。'
                  : 'Pushes JSON immediately when batch GPU jobs succeed, fail, or cancel.'}
              </p>
            </div>
            <div className="rounded-xl border border-hairline bg-surface px-4 py-3 text-xs space-y-1">
              <div className="font-semibold text-ink">
                {locale === 'zh' ? '② 如何防伪造？' : '② Signature verification'}
              </div>
              <p className="text-muted leading-relaxed">
                {locale === 'zh'
                  ? '每次推送携带 X-GpuBoats-Signature（HMAC-SHA256），用创建时密钥校验。'
                  : 'Every request includes X-GpuBoats-Signature (HMAC-SHA256).'}
              </p>
            </div>
            <div className="rounded-xl border border-hairline bg-surface px-4 py-3 text-xs space-y-1">
              <div className="font-semibold text-ink">
                {locale === 'zh' ? '③ SSRF 防护说明' : '③ SSRF protection'}
              </div>
              <p className="text-muted leading-relaxed">
                {locale === 'zh'
                  ? '默认仅放行公网 HTTPS；如需本机/内网回调，启动时设 GPU_BOATS_ALLOW_PRIVATE_WEBHOOKS=1。'
                  : 'Public HTTPS only by default; set GPU_BOATS_ALLOW_PRIVATE_WEBHOOKS=1 for LAN.'}
              </p>
            </div>
          </div>

          <Card className="p-5 space-y-4">
            <div className="flex items-center justify-between border-b border-hairline pb-3">
              <div className="flex items-center gap-2">
                <Bell className="h-4 w-4 text-brand" weight="duotone" />
                <h2 className="text-[15px] font-semibold text-ink">
                  {locale === 'zh' ? '添加新的回调地址' : 'Add Webhook Subscription'}
                </h2>
              </div>
              <Badge tone="neutral">HMAC-SHA256</Badge>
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
                  className="space-y-3.5"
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
                      setWhName('');
                      setWhUrl('');
                      onNotify('ok', `Webhook '${res.webhook.name}' created`);
                      await qc.invalidateQueries({ queryKey: ['webhooks'] });
                    } catch (err) {
                      onNotify('danger', err instanceof Error ? err.message : String(err));
                    } finally {
                      setCreatingWh(false);
                    }
                  }}
                >
                  <div className="grid grid-cols-1 sm:grid-cols-12 gap-3">
                    <label className="block space-y-1 sm:col-span-3">
                      <span className="text-xs font-medium text-secondary">
                        {locale === 'zh' ? '回调名称' : 'Name'}
                      </span>
                      <input
                        value={whName}
                        onChange={(e) => setWhName(e.target.value)}
                        placeholder={locale === 'zh' ? '例如：我的站点回调' : 'my-site-hook'}
                        className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none"
                      />
                    </label>
                    <label className="block space-y-1 sm:col-span-7">
                      <span className="text-xs font-medium text-secondary">
                        {locale === 'zh' ? '接收回调的 HTTPS URL' : 'Target HTTPS URL'}
                      </span>
                      <input
                        value={whUrl}
                        onChange={(e) => setWhUrl(e.target.value)}
                        placeholder="https://your-site.com/api/colab-webhook"
                        className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none"
                      />
                    </label>
                    <div className="sm:col-span-2 flex items-end">
                      <Button
                        type="submit"
                        variant="primary"
                        disabled={creatingWh || !whName.trim() || !whUrl.trim() || whEvents.length === 0}
                        className="w-full"
                      >
                        <Plus className="h-3.5 w-3.5" />
                        {locale === 'zh' ? '添加' : 'Add'}
                      </Button>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-xs text-muted mr-1">
                      {locale === 'zh' ? '订阅事件：' : 'Events:'}
                    </span>
                    {WEBHOOK_EVENTS.map((ev) => {
                      const checked = whEvents.includes(ev.id);
                      return (
                        <label
                          key={ev.id}
                          className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs cursor-pointer transition-colors ${
                            checked
                              ? 'border-brand-border bg-brand-soft text-brand font-medium'
                              : 'border-hairline bg-canvas text-muted hover:text-ink'
                          }`}
                        >
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={(e) =>
                              setWhEvents((prev) =>
                                e.target.checked
                                  ? [...prev, ev.id]
                                  : prev.filter((x) => x !== ev.id)
                              )
                            }
                            className="accent-brand"
                          />
                          <span>{locale === 'zh' ? ev.zh : ev.en}</span>
                        </label>
                      );
                    })}
                  </div>
                </form>

                {createdWhSecret && (
                  <div className="rounded-xl border border-brand-border bg-brand-soft/60 p-3.5 space-y-2 text-sm">
                    <div className="font-semibold text-ink">
                      {locale === 'zh'
                        ? 'HMAC 签名密钥（仅展示这一次，请立即保存）：'
                        : 'HMAC signing secret (shown once):'}
                    </div>
                    <div className="flex items-center gap-2">
                      <code className="flex-1 truncate rounded-lg border border-hairline bg-surface px-3 py-1.5 font-mono text-xs text-ink">
                        {createdWhSecret}
                      </code>
                      <Button
                        variant="secondary"
                        size="sm"
                        onClick={() => copyText(createdWhSecret, 'wh-secret')}
                      >
                        {copiedTag === 'wh-secret' ? (
                          <Check className="h-3.5 w-3.5 text-ok" />
                        ) : (
                          <Copy className="h-3.5 w-3.5" />
                        )}
                        {copiedTag === 'wh-secret'
                          ? locale === 'zh'
                            ? '已复制'
                            : 'Copied'
                          : locale === 'zh'
                            ? '复制密钥'
                            : 'Copy'}
                      </Button>
                    </div>
                  </div>
                )}

                {allWebhooks.length === 0 ? (
                  <EmptyState
                    compact
                    icon={<Bell className="h-4 w-4" />}
                    title={locale === 'zh' ? '尚未配置任何 Webhook' : 'No Webhooks Configured'}
                    description={
                      locale === 'zh'
                        ? '如果你只是同步调用按需模型端点，可以完全不配 Webhook；需要异步长任务推送通知时再在此添加。'
                        : 'Optional—only needed when you want async push notifications for long batch jobs.'
                    }
                  />
                ) : (
                  <div className="overflow-hidden rounded-xl border border-hairline bg-canvas">
                    <div className="divide-y divide-hairline">
                      {webhooksPagination.pageItems.map((wh) => (
                        <div
                          key={wh.id}
                          className="px-4 py-3 flex flex-wrap items-center justify-between gap-2 text-sm"
                        >
                          <div className="min-w-0">
                            <div className="font-semibold text-ink">{wh.name}</div>
                            <div className="font-mono text-xs text-muted truncate">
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
                              disabled={deletingWhIds.has(wh.id)}
                              onClick={async () => {
                                setDeletingWhIds((prev) => {
                                  const next = new Set(prev);
                                  next.add(wh.id);
                                  return next;
                                });
                                try {
                                  await client.deleteWebhook(wh.id);
                                  onNotify('ok', `Deleted webhook ${wh.name}`);
                                  await qc.invalidateQueries({ queryKey: ['webhooks'] });
                                } catch (err) {
                                  onNotify(
                                    'danger',
                                    err instanceof Error ? err.message : String(err)
                                  );
                                } finally {
                                  setDeletingWhIds((prev) => {
                                    const next = new Set(prev);
                                    next.delete(wh.id);
                                    return next;
                                  });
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
        </div>
      )}
    </div>
  );
};

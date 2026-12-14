import {
  ArrowLeft,
  ArrowRight,
  ArrowsClockwise,
  Check,
  CheckCircle,
  Cloud,
  Copy,
  Cpu,
  Key,
  Lightning,
  Lock,
  Plus,
  ShieldCheck,
  TerminalWindow,
  WarningCircle,
} from '@phosphor-icons/react';
import React, { useEffect, useMemo, useState } from 'react';
import type {
  AccountRecord,
  ApiClient,
  ProviderInfo,
  UsageSnapshot,
} from '../lib/api';
import { formatAccountStatus, type Locale } from '../lib/i18n';
import {
  Pagination,
  TABLE_PAGE_SIZES,
  useClientPagination,
} from './ui/Pagination';
import {
  Badge,
  Button,
  Card,
  EmptyState,
  statusToTone,
} from './ui/primitives';

type AccountPageTab = 'list' | 'add';
type WizardStep = 1 | 2 | 3;

interface ProviderMeta {
  id: string;
  titleZh: string;
  titleEn: string;
  badgeZh: string;
  badgeEn: string;
  badgeTone: 'brand' | 'ok' | 'neutral';
  summaryZh: string;
  summaryEn: string;
  securityZh: string;
  securityEn: string;
  defaultGpus: string[];
  defaultId: string;
  defaultLabelZh: string;
  defaultLabelEn: string;
}

const PROVIDER_CATALOG: ReadonlyArray<ProviderMeta> = [
  {
    id: 'colab',
    titleZh: 'Google Colab 订阅算力',
    titleEn: 'Google Colab Subscription',
    badgeZh: '推荐首选',
    badgeEn: 'Recommended',
    badgeTone: 'brand',
    summaryZh: '直接复用你的 Google AI Pro / Ultra 订阅附带 Compute Units，闲置自动释放不浪费额度。',
    summaryEn: 'Use Compute Units bundled with Google AI Pro / Ultra; auto-releases when idle.',
    securityZh: '官方 OAuth2 终端授权 · Token 以 AES-256-GCM 加密存本机 Vault，不接触密码',
    securityEn: 'Official OAuth2 CLI auth · AES-256-GCM encrypted in local Vault',
    defaultGpus: ['T4', 'L4', 'G4', 'A100'],
    defaultId: 'my-colab',
    defaultLabelZh: '我的 Google Colab Pro',
    defaultLabelEn: 'My Google Colab Pro',
  },
  {
    id: 'runpod',
    titleZh: 'RunPod 按量云 GPU',
    titleEn: 'RunPod On-Demand Cloud GPU',
    badgeZh: '按秒按量',
    badgeEn: 'Pay-as-you-go',
    badgeTone: 'neutral',
    summaryZh: '按秒计费、无 Colab 会话时长或空闲回收限制，适合长任务微调与高吞吐批处理。',
    summaryEn: 'Per-second cloud GPUs without Colab idle limits; ideal for long batch & fine-tuning.',
    securityZh: '填写 rpa_... API Key · 后端加密落盘本地 Vault，绝不入库或回传前端',
    securityEn: 'rpa_... API key encrypted straight into local Vault; never stored in SQLite',
    defaultGpus: ['L4', 'RTX 4090', 'A100', 'H100'],
    defaultId: 'my-runpod',
    defaultLabelZh: 'RunPod 云端算力',
    defaultLabelEn: 'RunPod Cloud GPU',
  },
  {
    id: 'ssh',
    titleZh: '自有 SSH GPU 服务器',
    titleEn: 'Self-Hosted SSH GPU Node',
    badgeZh: '零额外云费',
    badgeEn: 'Zero Cloud Fee',
    badgeTone: 'neutral',
    summaryZh: '接入你自己的 Linux GPU 主机、PVE 虚拟机或局域网工作站，复用现有显卡。',
    summaryEn: 'Connect your own Linux GPU server, PVE VM, or local workstation over SSH.',
    securityZh: '私钥不经浏览器 · 通过本地终端 CLI 读取 ssh.json 安全导入 Vault',
    securityEn: 'Private key never touches browser · imported locally via CLI ssh.json',
    defaultGpus: ['LOCAL GPU', 'CUDA'],
    defaultId: 'my-gpu-box',
    defaultLabelZh: '自建 Linux GPU 节点',
    defaultLabelEn: 'Local Linux GPU Node',
  },
  {
    id: 'mock',
    titleZh: '本地 Mock 模拟算力',
    titleEn: 'Local Mock Provider',
    badgeZh: '零扣费演练',
    badgeEn: 'Zero-Cost Sandbox',
    badgeTone: 'ok',
    summaryZh: '仅在 Mock 沙箱模式下可用：不连真卡、不扣 CU，用于 10 秒走通任务与按需端点全链路。',
    summaryEn: 'Available in mock mode: simulates GPUs & CU without touching real cloud quotas.',
    securityZh: '纯本机内存模拟 · 无需外部凭据，立即可用',
    securityEn: 'Local in-memory simulator · no external credentials required',
    defaultGpus: ['CPU', 'T4', 'L4', 'A100'],
    defaultId: 'mock-sandbox',
    defaultLabelZh: '本地模拟演练账号',
    defaultLabelEn: 'Local Mock Sandbox',
  },
];

function sanitizeAccountId(raw: string): string {
  return raw
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 48);
}

function makeUniqueAccountId(base: string, existing: AccountRecord[]): string {
  const clean = sanitizeAccountId(base) || 'my-account';
  const taken = new Set(existing.map((a) => a.id));
  if (!taken.has(clean)) return clean;
  for (let i = 2; i < 100; i += 1) {
    const cand = `${clean}-${i}`;
    if (!taken.has(cand)) return cand;
  }
  return `${clean}-${Date.now().toString().slice(-4)}`;
}

function providerBadgeStyle(provider: string): string {
  if (provider === 'colab') return 'bg-brand-soft text-brand border-brand-border';
  if (provider === 'mock') return 'bg-ok-soft text-ok border-ok/25';
  if (provider === 'runpod') return 'bg-subtle text-ink border-border-strong';
  return 'bg-subtle text-secondary border-hairline';
}

interface AccountsViewProps {
  client: ApiClient;
  locale: Locale;
  hasAdminScope: boolean;
  accounts: AccountRecord[];
  providers: ProviderInfo[];
  isLoading: boolean;
  onNotify: (tone: 'ok' | 'danger', msg: string) => void;
  onRefresh: () => Promise<void>;
  onOpenConnectionModal: () => void;
  onNavigate: (target: 'quickstart' | 'endpoints') => void;
}

export const AccountsView: React.FC<AccountsViewProps> = ({
  client,
  locale,
  hasAdminScope,
  accounts,
  providers,
  isLoading,
  onNotify,
  onRefresh,
  onOpenConnectionModal,
  onNavigate,
}) => {
  // User choice 2A: default to 'list' when accounts exist, 'add' when empty
  const [userToggledTab, setUserToggledTab] = useState(false);
  const [activeTab, setActiveTab] = useState<AccountPageTab>(() =>
    accounts.length > 0 ? 'list' : 'add'
  );
  const [wizardStep, setWizardStep] = useState<WizardStep>(1);

  // Sync default tab once initial load finishes if user hasn't manually switched
  useEffect(() => {
    if (isLoading || userToggledTab) return;
    setActiveTab(accounts.length > 0 ? 'list' : 'add');
  }, [accounts.length, isLoading, userToggledTab]);

  // Available providers on this server
  const enabledProviderSet = useMemo(
    () => new Set(providers.map((p) => p.name)),
    [providers]
  );

  const visibleProviders = useMemo(() => {
    const showMock = enabledProviderSet.has('mock');
    return PROVIDER_CATALOG.filter((p) => (p.id === 'mock' ? showMock : true)).map((meta) => {
      const live = providers.find((x) => x.name === meta.id);
      return {
        ...meta,
        enabledOnServer: enabledProviderSet.size === 0 || enabledProviderSet.has(meta.id),
        accelerators: live?.accelerators?.length ? live.accelerators : meta.defaultGpus,
        metered: live ? live.supports_usage_query : meta.id !== 'ssh',
      };
    });
  }, [providers, enabledProviderSet]);

  // Wizard state
  const defaultProviderId = useMemo(() => {
    if (enabledProviderSet.has('colab')) return 'colab';
    if (providers.length > 0) return providers[0].name;
    return 'colab';
  }, [enabledProviderSet, providers]);

  const [selectedProvider, setSelectedProvider] = useState<string>(defaultProviderId);
  const [accId, setAccId] = useState(() => makeUniqueAccountId('my-colab', accounts));
  const [accLabel, setAccLabel] = useState(
    locale === 'zh' ? '我的 Google Colab Pro' : 'My Google Colab Pro'
  );
  const [runpodKey, setRunpodKey] = useState('');
  const [showRunpodKey, setShowRunpodKey] = useState(false);

  // SSH local template builder state (never sent over HTTP)
  const [sshHost, setSshHost] = useState('192.168.1.50');
  const [sshPort, setSshPort] = useState('22');
  const [sshUser, setSshUser] = useState('ubuntu');
  const [sshKeyPath, setSshKeyPath] = useState('~/.ssh/id_ed25519');
  const sshWorkDir = '/tmp/colab-casa-jobs';

  // Step 3 state
  const [createdAccount, setCreatedAccount] = useState<AccountRecord | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [syncingId, setSyncingId] = useState<string | null>(null);
  const [unfreezingId, setUnfreezingId] = useState<string | null>(null);
  const [usageSnapshots, setUsageSnapshots] = useState<Record<string, UsageSnapshot>>({});
  const [expandedAuthAccId, setExpandedAuthAccId] = useState<string | null>(null);
  const [copiedTag, setCopiedTag] = useState<string | null>(null);

  const accountsPagination = useClientPagination(accounts, 10, TABLE_PAGE_SIZES);

  const currentProviderMeta =
    visibleProviders.find((p) => p.id === selectedProvider) ?? visibleProviders[0];

  const cleanId = sanitizeAccountId(accId);
  const idAlreadyTaken = useMemo(
    () => Boolean(cleanId) && accounts.some((a) => a.id === cleanId),
    [accounts, cleanId]
  );

  const copyText = (text: string, tag: string) => {
    void navigator.clipboard?.writeText(text);
    setCopiedTag(tag);
    window.setTimeout(() => {
      setCopiedTag((cur) => (cur === tag ? null : cur));
    }, 1800);
  };

  const selectProviderAndProceed = (providerId: string, goNext: boolean) => {
    const meta = visibleProviders.find((p) => p.id === providerId);
    setSelectedProvider(providerId);
    if (meta) {
      setAccId(makeUniqueAccountId(meta.defaultId, accounts));
      setAccLabel(locale === 'zh' ? meta.defaultLabelZh : meta.defaultLabelEn);
    }
    setRunpodKey('');
    if (goNext) setWizardStep(2);
  };

  const startFreshWizard = () => {
    setUserToggledTab(true);
    setActiveTab('add');
    setCreatedAccount(null);
    setWizardStep(1);
    const meta = visibleProviders.find((p) => p.id === defaultProviderId) ?? visibleProviders[0];
    if (meta) {
      setSelectedProvider(meta.id);
      setAccId(makeUniqueAccountId(meta.defaultId, accounts));
      setAccLabel(locale === 'zh' ? meta.defaultLabelZh : meta.defaultLabelEn);
    }
    setRunpodKey('');
  };

  const handleRegisterAccount = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!hasAdminScope) {
      onNotify(
        'danger',
        locale === 'zh'
          ? '登记账号需要 admin 作用域，请使用 .bootstrap_api_key 连接。'
          : 'Registering accounts requires admin scope.'
      );
      return;
    }
    if (!cleanId || !accLabel.trim()) {
      onNotify(
        'danger',
        locale === 'zh' ? '请填写合法的账号代号和备注名称。' : 'Please enter a valid account ID and label.'
      );
      return;
    }
    if (idAlreadyTaken) {
      onNotify(
        'danger',
        locale === 'zh'
          ? `账号代号 ${cleanId} 已存在，请换一个代号。`
          : `Account ID ${cleanId} already exists.`
      );
      return;
    }
    if (selectedProvider === 'runpod' && !runpodKey.trim()) {
      onNotify(
        'danger',
        locale === 'zh'
          ? 'RunPod 账号需要填写 API Key（rpa_...），将加密存入本机 Vault。'
          : 'RunPod requires an API key (rpa_...).'
      );
      return;
    }

    setSubmitting(true);
    try {
      const creds =
        selectedProvider === 'runpod' ? { api_key: runpodKey.trim() } : undefined;
      const created = await client.createAccount(
        cleanId,
        accLabel.trim(),
        selectedProvider,
        creds
      );
      setRunpodKey('');
      setCreatedAccount(created);
      setWizardStep(3);
      onNotify(
        'ok',
        locale === 'zh'
          ? selectedProvider === 'colab'
            ? `账号记录 ${created.id} 已登记，请按第 3 步执行一次 OAuth 授权`
            : `算力账号 ${created.id} 已登记并就绪`
          : `Account ${created.id} registered (${selectedProvider})`
      );
      await onRefresh();
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  const handleSyncUsage = async (accountIdToSync: string) => {
    setSyncingId(accountIdToSync);
    try {
      const snap = await client.syncUsage(accountIdToSync);
      setUsageSnapshots((prev) => ({ ...prev, [accountIdToSync]: snap }));
      onNotify(
        'ok',
        locale === 'zh'
          ? `已同步 ${accountIdToSync} 最新余额：${snap.cu_balance.toFixed(2)} CU`
          : `Synced ${accountIdToSync}: ${snap.cu_balance.toFixed(2)} CU`
      );
      await onRefresh();
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setSyncingId(null);
    }
  };

  const handleUnfreeze = async (accountIdToUnfreeze: string) => {
    setUnfreezingId(accountIdToUnfreeze);
    try {
      await client.unfreezeAccount(accountIdToUnfreeze);
      onNotify(
        'ok',
        locale === 'zh'
          ? `账号 ${accountIdToUnfreeze} 已解冻恢复正常`
          : `Account ${accountIdToUnfreeze} unfrozen`
      );
      await onRefresh();
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setUnfreezingId(null);
    }
  };

  const sshJsonPreview = useMemo(
    () =>
      JSON.stringify(
        {
          host: sshHost.trim() || '192.168.1.50',
          port: Number(sshPort) || 22,
          username: sshUser.trim() || 'ubuntu',
          private_key_path: sshKeyPath.trim() || '~/.ssh/id_ed25519',
          remote_work_dir: sshWorkDir.trim() || '/tmp/colab-casa-jobs',
        },
        null,
        2
      ),
    [sshHost, sshPort, sshUser, sshKeyPath, sshWorkDir]
  );

  const sshCliCmd = `colab-casa accounts create ${cleanId || 'my-gpu-box'} "${accLabel.trim() || 'Local GPU'}" --provider ssh --credentials-file ssh.json`;

  const knownBalanceTotal = useMemo(
    () =>
      accounts.reduce(
        (acc, item) => (item.cu_balance !== null ? acc + item.cu_balance : acc),
        0
      ),
    [accounts]
  );

  const liveCreatedAccount = createdAccount
    ? accounts.find((a) => a.id === createdAccount.id) ?? createdAccount
    : null;

  return (
    <div className="space-y-5 animate-panel" data-testid="accounts-guided-root">
      {/* Top Editorial Header + Segmented View Switch */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="space-y-1 min-w-0">
          <h1 className="text-[22px] sm:text-[24px] font-semibold tracking-tight text-ink">
            {activeTab === 'list'
              ? locale === 'zh'
                ? '算力平台'
                : 'Compute Platforms'
              : locale === 'zh'
                ? '接入新算力平台'
                : 'Connect Compute Platform'}
          </h1>
          <p className="text-sm text-muted">
            {activeTab === 'list'
              ? locale === 'zh'
                ? '统一管理已接入的云端与本地 GPU 算力平台；所有授权凭据均以 AES-256-GCM 加密存在本机 Vault'
                : 'Manage connected cloud and local GPU platforms; credentials stay encrypted in local Vault'
              : locale === 'zh'
                ? '按三步选好算力平台、登记并验证，全程不经过浏览器传输 Google 密码或 SSH 私钥'
                : 'Follow 3 steps to pick a platform, register, and verify—zero browser password exposure'}
          </p>
        </div>

        <div
          className="inline-flex items-center gap-1 rounded-2xl border border-hairline bg-surface p-1 shadow-xs"
          role="tablist"
          aria-label={locale === 'zh' ? '算力平台视图切换' : 'Platform view switch'}
        >
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'list'}
            data-testid="acc-tab-list"
            onClick={() => {
              setUserToggledTab(true);
              setActiveTab('list');
            }}
            className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-sm font-medium transition-all cursor-pointer ${
              activeTab === 'list'
                ? 'bg-brand-soft text-brand shadow-xs'
                : 'text-muted hover:text-ink'
            }`}
          >
            <span>{locale === 'zh' ? '已接入平台' : 'Connected'}</span>
            <span
              className={`inline-flex h-5 min-w-5 items-center justify-center rounded-full px-1.5 font-mono text-xs tabular ${
                activeTab === 'list' ? 'bg-brand text-white' : 'bg-subtle text-secondary'
              }`}
            >
              {accounts.length}
            </span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'add'}
            data-testid="acc-tab-add"
            onClick={startFreshWizard}
            className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-sm font-medium transition-all cursor-pointer ${
              activeTab === 'add'
                ? 'bg-brand-soft text-brand shadow-xs'
                : 'text-muted hover:text-ink'
            }`}
          >
            <Plus className="h-3.5 w-3.5" />
            <span>{locale === 'zh' ? '接入新平台' : 'Add Platform'}</span>
          </button>
        </div>
      </div>

      {/* =====================================================================
          TAB 1: REGISTERED ACCOUNTS LEDGER (Default when accounts.length > 0)
         ===================================================================== */}
      {activeTab === 'list' && (
        <div className="space-y-4 animate-panel" data-testid="acc-list-panel">
          <Card className="overflow-hidden">
            {/* Ledger Top Strip */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline px-5 py-3.5">
              <div className="flex flex-wrap items-center gap-2.5 text-sm">
                <span className="font-semibold text-ink">
                  {locale === 'zh'
                    ? `已接入 ${accounts.length} 个算力平台账号`
                    : `${accounts.length} Connected Platform Accounts`}
                </span>
                {accounts.length > 0 && (
                  <>
                    <span className="text-muted">·</span>
                    <span className="font-mono text-[13px] text-ok font-medium tabular">
                      {locale === 'zh'
                        ? `已知总余额 ${knownBalanceTotal.toFixed(1)} CU`
                        : `Known balance ${knownBalanceTotal.toFixed(1)} CU`}
                    </span>
                  </>
                )}
              </div>

              <Button variant="primary" size="sm" onClick={startFreshWizard}>
                <Plus className="h-3.5 w-3.5" />
                {locale === 'zh' ? '接入新平台' : 'Add Platform'}
              </Button>
            </div>

            {isLoading ? (
              <div className="p-6 space-y-3">
                <div className="h-16 rounded-xl bg-subtle animate-pulse" />
                <div className="h-16 rounded-xl bg-subtle animate-pulse" />
              </div>
            ) : accounts.length === 0 ? (
              <EmptyState
                icon={<Key className="h-5 w-5 text-brand" weight="duotone" />}
                title={locale === 'zh' ? '还没有接入算力平台' : 'No Compute Platforms Connected'}
                description={
                  locale === 'zh'
                    ? '先接入你的 Google Colab、RunPod 或自建 GPU 节点，即可使用「快速开始」与「按需模型端点」。'
                    : 'Connect your Google Colab, RunPod, or SSH GPU node to start running workloads.'
                }
                action={
                  <Button variant="primary" onClick={startFreshWizard}>
                    <Plus className="h-4 w-4" />
                    {locale === 'zh' ? '开始 3 步接入第一个平台' : 'Connect First Platform'}
                  </Button>
                }
              />
            ) : (
              <>
                <div className="divide-y divide-hairline">
                  {accountsPagination.pageItems.map((acc) => {
                    const snap = usageSnapshots[acc.id];
                    const snapAgeSec = snap
                      ? Math.max(0, Math.floor(Date.now() / 1000 - snap.sampled_at))
                      : 0;
                    const snapStale = Boolean(snap && snapAgeSec > 900);
                    const authExpanded = expandedAuthAccId === acc.id;
                    const authCmd = `colab-casa accounts auth ${acc.id}`;

                    return (
                      <div
                        key={acc.id}
                        data-account-row={acc.id}
                        className="px-5 py-4 space-y-3 hover:bg-canvas/60 transition-colors"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-4">
                          <div className="flex items-center gap-3 min-w-0 flex-1">
                            <span
                              className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border font-mono text-xs font-semibold uppercase ${providerBadgeStyle(acc.provider)}`}
                            >
                              {acc.provider.slice(0, 3)}
                            </span>
                            <div className="min-w-0 space-y-1 flex-1">
                              <div className="flex flex-wrap items-center gap-2">
                                <span className="font-mono text-sm font-semibold text-ink">
                                  {acc.id}
                                </span>
                                <Badge tone="neutral">{acc.provider}</Badge>
                                <span className="truncate text-sm text-secondary">
                                  {acc.label}
                                </span>
                                <Badge tone={statusToTone(acc.status)} mono={false}>
                                  {formatAccountStatus(acc.status, locale)}
                                </Badge>
                              </div>

                              <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-xs text-muted tabular">
                                <span>
                                  {locale === 'zh' ? '可用余额：' : 'Balance: '}
                                  <strong className="text-ink font-semibold">
                                    {acc.cu_balance !== null
                                      ? `${acc.cu_balance.toFixed(2)} CU`
                                      : locale === 'zh'
                                        ? '尚未同步'
                                        : 'Not synced'}
                                  </strong>
                                </span>
                                {snap && (
                                  <>
                                    <span>
                                      ·{' '}
                                      {new Date(snap.sampled_at * 1000).toLocaleTimeString()}
                                    </span>
                                    {snap.usage_rate_per_hr !== null && (
                                      <span>· {snap.usage_rate_per_hr.toFixed(2)} CU/hr</span>
                                    )}
                                    {snapStale && (
                                      <Badge tone="warn" mono={false}>
                                        {locale === 'zh' ? '余额已陈旧' : 'Stale'}
                                      </Badge>
                                    )}
                                  </>
                                )}
                              </div>
                            </div>
                          </div>

                          <div className="flex flex-wrap items-center gap-2 shrink-0">
                            {acc.provider === 'colab' && (
                              <Button
                                variant="ghost"
                                size="sm"
                                onClick={() =>
                                  setExpandedAuthAccId((cur) =>
                                    cur === acc.id ? null : acc.id
                                  )
                                }
                              >
                                <TerminalWindow className="h-3.5 w-3.5" />
                                {locale === 'zh' ? '授权命令' : 'Auth CLI'}
                              </Button>
                            )}

                            <Button
                              variant="secondary"
                              size="sm"
                              disabled={syncingId === acc.id}
                              onClick={() => void handleSyncUsage(acc.id)}
                            >
                              <ArrowsClockwise
                                className={`h-3.5 w-3.5 ${syncingId === acc.id ? 'animate-spin text-brand' : ''}`}
                              />
                              {locale === 'zh' ? '同步余额' : 'Sync Usage'}
                            </Button>

                            {acc.status === 'frozen' && hasAdminScope && (
                              <Button
                                variant="primary"
                                size="sm"
                                disabled={unfreezingId === acc.id}
                                onClick={() => void handleUnfreeze(acc.id)}
                              >
                                <ShieldCheck className="h-3.5 w-3.5" />
                                {locale === 'zh' ? '解冻账号' : 'Unfreeze'}
                              </Button>
                            )}
                          </div>
                        </div>

                        {/* Inline Colab OAuth command helper */}
                        {authExpanded && (
                          <div className="rounded-xl border border-hairline bg-canvas p-3.5 space-y-2 animate-panel">
                            <div className="text-xs text-secondary">
                              {locale === 'zh'
                                ? '在运行 colab-casa 的本机/服务器终端执行下方命令完成或刷新 Google OAuth2 授权（Token 加密存于本地 Vault）：'
                                : 'Run this command on your Colab.casa host to complete or refresh Google OAuth2 authorization:'}
                            </div>
                            <div className="flex items-center gap-2">
                              <code className="flex-1 truncate rounded-lg border border-hairline bg-surface px-3 py-1.5 font-mono text-xs text-ink">
                                {authCmd}
                              </code>
                              <Button
                                variant="secondary"
                                size="sm"
                                onClick={() => copyText(authCmd, `row-${acc.id}`)}
                              >
                                {copiedTag === `row-${acc.id}` ? (
                                  <Check className="h-3.5 w-3.5 text-ok" />
                                ) : (
                                  <Copy className="h-3.5 w-3.5" />
                                )}
                                {copiedTag === `row-${acc.id}`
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
                      </div>
                    );
                  })}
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

      {/* =====================================================================
          TAB 2: 3-STEP GUIDED ACCOUNT ONBOARDING WIZARD
         ===================================================================== */}
      {activeTab === 'add' && (
        <div className="space-y-4 animate-panel" data-testid="acc-wizard-panel">
          {/* Horizontal 3-Step Indicator */}
          <div className="flex flex-wrap items-center gap-2 sm:gap-3">
            {(
              [
                { n: 1 as const, zh: '选算力来源', en: 'Choose Provider' },
                { n: 2 as const, zh: '填写并登记', en: 'Configure & Register' },
                { n: 3 as const, zh: '授权与余额验证', en: 'Authorize & Verify' },
              ] as const
            ).map((s, idx) => {
              const active = wizardStep === s.n;
              const done = wizardStep > s.n;
              const clickable = s.n < wizardStep || (s.n === 2 && wizardStep === 1);
              return (
                <React.Fragment key={s.n}>
                  <button
                    type="button"
                    disabled={!clickable && !active}
                    onClick={() => {
                      if (s.n === 1) setWizardStep(1);
                      else if (s.n === 2) setWizardStep(2);
                    }}
                    className={`inline-flex items-center gap-2 rounded-full border px-3.5 py-1.5 text-[13px] transition-colors ${
                      active
                        ? 'border-brand-border bg-brand-soft font-semibold text-brand'
                        : done
                          ? 'border-ok/30 bg-ok-soft text-ok font-medium cursor-pointer'
                          : 'border-hairline bg-surface text-muted'
                    } ${clickable ? 'cursor-pointer hover:border-brand-border' : ''}`}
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

          {/* Admin scope guard */}
          {!hasAdminScope && (
            <Card className="p-5 flex flex-wrap items-center justify-between gap-3 border-warn/30 bg-warn-soft/50">
              <div className="flex items-start gap-2.5 text-sm text-ink">
                <WarningCircle className="h-5 w-5 text-warn shrink-0 mt-0.5" weight="fill" />
                <div>
                  <div className="font-semibold">
                    {locale === 'zh'
                      ? '当前连接的密钥缺少 admin 权限'
                      : 'Current API key lacks admin scope'}
                  </div>
                  <div className="text-secondary text-[13px] mt-0.5">
                    {locale === 'zh'
                      ? '登记或管理算力账号需要使用管理员密钥（.bootstrap_api_key），请先在连接弹窗切换密钥。'
                      : 'Registering accounts requires an Admin Key (.bootstrap_api_key).'}
                  </div>
                </div>
              </div>
              <Button variant="secondary" size="sm" onClick={onOpenConnectionModal}>
                {locale === 'zh' ? '切换管理员密钥' : 'Switch Key'}
              </Button>
            </Card>
          )}

          {/* ---------- STEP 1: CHOOSE PROVIDER ---------- */}
          {wizardStep === 1 && (
            <div
              className={`grid grid-cols-1 gap-4 ${
                visibleProviders.length === 4 ? 'md:grid-cols-2' : 'md:grid-cols-3'
              }`}
              data-testid="acc-step1-providers"
            >
              {visibleProviders.map((prov) => {
                const selected = prov.id === selectedProvider;
                return (
                  <button
                    key={prov.id}
                    type="button"
                    data-provider-card={prov.id}
                    onClick={() => selectProviderAndProceed(prov.id, true)}
                    className={`group flex flex-col justify-between rounded-2xl border p-4 text-left transition-all cursor-pointer active:scale-[0.99] ${
                      selected
                        ? 'border-brand bg-surface shadow-stage ring-1 ring-brand/15'
                        : 'border-hairline bg-surface shadow-stage hover:border-brand-border'
                    }`}
                  >
                    <div className="space-y-2.5">
                      <div className="flex items-center justify-between gap-2">
                        <span
                          className={`inline-flex h-9 w-9 items-center justify-center rounded-xl border ${providerBadgeStyle(prov.id)}`}
                        >
                          {prov.id === 'colab' ? (
                            <Lightning className="h-4 w-4" weight="duotone" />
                          ) : prov.id === 'runpod' ? (
                            <Cloud className="h-4 w-4" weight="duotone" />
                          ) : prov.id === 'ssh' ? (
                            <TerminalWindow className="h-4 w-4" weight="duotone" />
                          ) : (
                            <Cpu className="h-4 w-4" weight="duotone" />
                          )}
                        </span>
                        <div className="flex items-center gap-1.5">
                          <Badge tone={prov.badgeTone} mono={false}>
                            {locale === 'zh' ? prov.badgeZh : prov.badgeEn}
                          </Badge>
                          {!prov.enabledOnServer && (
                            <Badge tone="neutral" mono={false}>
                              {locale === 'zh' ? '当前模式未启用' : 'Not active'}
                            </Badge>
                          )}
                        </div>
                      </div>

                      <div>
                        <h2 className="text-[15px] font-semibold text-ink">
                          {locale === 'zh' ? prov.titleZh : prov.titleEn}
                        </h2>
                        <p className="mt-1 text-[13px] leading-relaxed text-secondary">
                          {locale === 'zh' ? prov.summaryZh : prov.summaryEn}
                        </p>
                      </div>

                      <div className="flex flex-wrap gap-1.5">
                        {prov.accelerators.map((g) => (
                          <span
                            key={g}
                            className="rounded-md border border-hairline bg-canvas px-2 py-0.5 font-mono text-xs text-secondary"
                          >
                            {g}
                          </span>
                        ))}
                      </div>
                    </div>

                    <div className="mt-3 pt-2.5 border-t border-hairline space-y-2">
                      <div className="flex items-start gap-1.5 text-xs text-muted">
                        <Lock className="h-3.5 w-3.5 shrink-0 mt-0.5 text-ok" />
                        <span>{locale === 'zh' ? prov.securityZh : prov.securityEn}</span>
                      </div>
                      <div className="flex items-center justify-between text-[13px] font-medium text-brand">
                        <span>
                          {locale === 'zh' ? '选择此算力并配置' : 'Select & Configure'}
                        </span>
                        <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-0.5" />
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          )}

          {/* ---------- STEP 2: CONFIGURE & REGISTER ---------- */}
          {wizardStep === 2 && currentProviderMeta && (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start" data-testid="acc-step2-config">
              {/* Left: Form or SSH Generator */}
              <Card className="lg:col-span-7 p-6 space-y-5">
                <div className="flex items-center justify-between gap-3 border-b border-hairline pb-4">
                  <div className="flex items-center gap-3 min-w-0">
                    <span
                      className={`inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border ${providerBadgeStyle(currentProviderMeta.id)}`}
                    >
                      {currentProviderMeta.id === 'colab' ? (
                        <Lightning className="h-4 w-4" weight="duotone" />
                      ) : currentProviderMeta.id === 'runpod' ? (
                        <Cloud className="h-4 w-4" weight="duotone" />
                      ) : currentProviderMeta.id === 'ssh' ? (
                        <TerminalWindow className="h-4 w-4" weight="duotone" />
                      ) : (
                        <Cpu className="h-4 w-4" weight="duotone" />
                      )}
                    </span>
                    <div className="min-w-0">
                      <div className="text-[15px] font-semibold text-ink">
                        {locale === 'zh' ? currentProviderMeta.titleZh : currentProviderMeta.titleEn}
                      </div>
                      <div className="text-xs text-muted">
                        {locale === 'zh'
                          ? `可用加速卡：${currentProviderMeta.accelerators.join(' · ')}`
                          : `Accelerators: ${currentProviderMeta.accelerators.join(' · ')}`}
                      </div>
                    </div>
                  </div>
                  <Button variant="ghost" size="sm" onClick={() => setWizardStep(1)}>
                    <ArrowLeft className="h-3.5 w-3.5" />
                    {locale === 'zh' ? '更换算力' : 'Change'}
                  </Button>
                </div>

                {selectedProvider === 'ssh' ? (
                  /* SSH: Safe CLI-based setup generator (never sends private key through browser) */
                  <div className="space-y-4">
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                      <label className="block space-y-1">
                        <span className="text-[13px] font-medium text-secondary">
                          {locale === 'zh' ? '节点代号' : 'Node Account ID'}
                        </span>
                        <input
                          value={accId}
                          onChange={(e) => setAccId(e.target.value)}
                          placeholder="my-gpu-box"
                          className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none"
                        />
                      </label>
                      <label className="block space-y-1">
                        <span className="text-[13px] font-medium text-secondary">
                          {locale === 'zh' ? '备注名称' : 'Display Label'}
                        </span>
                        <input
                          value={accLabel}
                          onChange={(e) => setAccLabel(e.target.value)}
                          className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none"
                        />
                      </label>
                      <label className="block space-y-1">
                        <span className="text-[13px] font-medium text-secondary">
                          {locale === 'zh' ? '服务器 IP / 域名' : 'Host / IP'}
                        </span>
                        <input
                          value={sshHost}
                          onChange={(e) => setSshHost(e.target.value)}
                          className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none"
                        />
                      </label>
                      <div className="grid grid-cols-2 gap-2">
                        <label className="block space-y-1">
                          <span className="text-[13px] font-medium text-secondary">
                            {locale === 'zh' ? 'SSH 用户' : 'User'}
                          </span>
                          <input
                            value={sshUser}
                            onChange={(e) => setSshUser(e.target.value)}
                            className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none"
                          />
                        </label>
                        <label className="block space-y-1">
                          <span className="text-[13px] font-medium text-secondary">
                            {locale === 'zh' ? '端口' : 'Port'}
                          </span>
                          <input
                            value={sshPort}
                            onChange={(e) => setSshPort(e.target.value)}
                            className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none"
                          />
                        </label>
                      </div>
                      <label className="block space-y-1 sm:col-span-2">
                        <span className="text-[13px] font-medium text-secondary">
                          {locale === 'zh' ? '控制平面宿主机上的 SSH 私钥路径' : 'SSH Private Key Path on Host'}
                        </span>
                        <input
                          value={sshKeyPath}
                          onChange={(e) => setSshKeyPath(e.target.value)}
                          className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none"
                        />
                      </label>
                    </div>

                    <div className="space-y-2">
                      <div className="flex items-center justify-between text-[13px] font-medium text-ink">
                        <span>
                          {locale === 'zh'
                            ? '① 在终端保存为 ssh.json'
                            : '① Save as ssh.json on host'}
                        </span>
                        <Button
                          variant="ghost"
                          size="sm"
                          onClick={() => copyText(sshJsonPreview, 'ssh-json')}
                        >
                          {copiedTag === 'ssh-json' ? (
                            <Check className="h-3.5 w-3.5 text-ok" />
                          ) : (
                            <Copy className="h-3.5 w-3.5" />
                          )}
                          {copiedTag === 'ssh-json'
                            ? locale === 'zh'
                              ? '已复制'
                              : 'Copied'
                            : locale === 'zh'
                              ? '复制 JSON'
                              : 'Copy JSON'}
                        </Button>
                      </div>
                      <pre className="overflow-x-auto rounded-xl border border-hairline bg-canvas p-3 font-mono text-xs text-ink">
                        {sshJsonPreview}
                      </pre>
                    </div>

                    <div className="space-y-2">
                      <div className="flex items-center justify-between text-[13px] font-medium text-ink">
                        <span>
                          {locale === 'zh'
                            ? '② 在终端运行导入命令'
                            : '② Run import command in terminal'}
                        </span>
                        <Button
                          variant="ghost"
                          size="sm"
                          onClick={() => copyText(sshCliCmd, 'ssh-cmd')}
                        >
                          {copiedTag === 'ssh-cmd' ? (
                            <Check className="h-3.5 w-3.5 text-ok" />
                          ) : (
                            <Copy className="h-3.5 w-3.5" />
                          )}
                          {copiedTag === 'ssh-cmd'
                            ? locale === 'zh'
                              ? '已复制'
                              : 'Copied'
                            : locale === 'zh'
                              ? '复制命令'
                              : 'Copy Command'}
                        </Button>
                      </div>
                      <code className="block overflow-x-auto rounded-xl border border-hairline bg-canvas px-3 py-2.5 font-mono text-xs text-ink whitespace-nowrap">
                        {sshCliCmd}
                      </code>
                    </div>

                    <div className="pt-2 flex justify-end">
                      <Button
                        variant="primary"
                        onClick={async () => {
                          await onRefresh();
                          setUserToggledTab(true);
                          setActiveTab('list');
                        }}
                      >
                        <ArrowsClockwise className="h-4 w-4" />
                        {locale === 'zh'
                          ? '已在终端导入，刷新查看账号列表'
                          : 'Done in CLI — Refresh List'}
                      </Button>
                    </div>
                  </div>
                ) : (
                  /* Colab / RunPod / Mock registration form */
                  <form className="space-y-4" onSubmit={(e) => void handleRegisterAccount(e)}>
                    <label className="block space-y-1.5">
                      <div className="flex items-center justify-between">
                        <span className="text-sm font-medium text-ink">
                          {locale === 'zh'
                            ? '1. 给账号起个简短代号（Account ID）'
                            : '1. Short Account ID'}
                        </span>
                        {idAlreadyTaken && (
                          <Badge tone="warn" mono={false}>
                            {locale === 'zh' ? '代号已被占用' : 'Already exists'}
                          </Badge>
                        )}
                      </div>
                      <input
                        data-testid="acc-input-id"
                        value={accId}
                        onChange={(e) => setAccId(e.target.value)}
                        placeholder={currentProviderMeta.defaultId}
                        className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors"
                      />
                      <p className="text-xs text-muted">
                        {locale === 'zh'
                          ? '仅支持小写字母、数字和短横线（例如 my-colab），不需要填 Google 邮箱。'
                          : 'Lowercase letters, digits, dashes only (e.g. my-colab). No email needed.'}
                      </p>
                    </label>

                    <label className="block space-y-1.5">
                      <span className="text-sm font-medium text-ink">
                        {locale === 'zh' ? '2. 备注名称（方便你自己区分）' : '2. Friendly Display Label'}
                      </span>
                      <input
                        data-testid="acc-input-label"
                        value={accLabel}
                        onChange={(e) => setAccLabel(e.target.value)}
                        placeholder={
                          locale === 'zh'
                            ? currentProviderMeta.defaultLabelZh
                            : currentProviderMeta.defaultLabelEn
                        }
                        className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors"
                      />
                    </label>

                    {selectedProvider === 'runpod' && (
                      <label className="block space-y-1.5">
                        <div className="flex items-center justify-between">
                          <span className="text-sm font-medium text-ink">
                            {locale === 'zh' ? '3. RunPod API Key' : '3. RunPod API Key'}
                          </span>
                          <button
                            type="button"
                            onClick={() => setShowRunpodKey((v) => !v)}
                            className="text-xs text-brand hover:underline cursor-pointer"
                          >
                            {showRunpodKey
                              ? locale === 'zh'
                                ? '隐藏'
                                : 'Hide'
                              : locale === 'zh'
                                ? '显示明文'
                                : 'Show'}
                          </button>
                        </div>
                        <input
                          type={showRunpodKey ? 'text' : 'password'}
                          data-testid="acc-input-runpod-key"
                          value={runpodKey}
                          onChange={(e) => setRunpodKey(e.target.value)}
                          placeholder="rpa_..."
                          className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors"
                        />
                        <p className="text-xs text-muted">
                          {locale === 'zh'
                            ? '后端接收后立即用 AES-256-GCM 加密写入本机 Vault，不进 SQLite，也不会再返回浏览器。'
                            : 'Encrypted immediately with AES-256-GCM into local Vault; never stored in SQLite.'}
                        </p>
                      </label>
                    )}

                    <div className="pt-2 flex items-center justify-between gap-3">
                      <Button variant="ghost" onClick={() => setWizardStep(1)}>
                        <ArrowLeft className="h-4 w-4" />
                        {locale === 'zh' ? '上一步' : 'Back'}
                      </Button>
                      <Button
                        type="submit"
                        variant="primary"
                        data-testid="acc-register-submit"
                        disabled={
                          submitting ||
                          !hasAdminScope ||
                          !cleanId ||
                          !accLabel.trim() ||
                          idAlreadyTaken ||
                          (selectedProvider === 'runpod' && !runpodKey.trim())
                        }
                      >
                        <span>
                          {submitting
                            ? locale === 'zh'
                              ? '正在登记…'
                              : 'Registering…'
                            : selectedProvider === 'colab'
                              ? locale === 'zh'
                                ? '登记账号并获取授权命令'
                                : 'Register & Get Auth Command'
                              : locale === 'zh'
                                ? '完成登记并验证'
                                : 'Register & Verify'}
                        </span>
                        <ArrowRight className="h-4 w-4" />
                      </Button>
                    </div>
                  </form>
                )}
              </Card>

              {/* Right: Plain-Language Explainer & Security Promise Card */}
              <Card className="lg:col-span-5 p-5 space-y-4 bg-ok-soft/35 border-ok/25">
                <div className="inline-flex items-center gap-1.5 rounded-full border border-ok/30 bg-surface px-3 py-1 text-xs font-medium text-ok">
                  <ShieldCheck className="h-3.5 w-3.5" weight="fill" />
                  <span>
                    {selectedProvider === 'colab'
                      ? locale === 'zh'
                        ? 'Google Colab 接入原理'
                        : 'How Colab Auth Works'
                      : selectedProvider === 'runpod'
                        ? locale === 'zh'
                          ? '如何获取 RunPod API Key'
                          : 'Where to Get RunPod API Key'
                        : selectedProvider === 'ssh'
                          ? locale === 'zh'
                            ? '为何通过 CLI 导入 SSH 私钥'
                            : 'Why Import SSH via CLI'
                          : locale === 'zh'
                            ? '本地沙箱模式说明'
                            : 'Mock Sandbox Info'}
                  </span>
                </div>

                {selectedProvider === 'colab' && (
                  <ol className="space-y-3 text-[13.5px] leading-relaxed text-secondary">
                    <li className="flex items-start gap-2.5">
                      <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-brand-soft font-mono text-xs font-semibold text-brand">
                        1
                      </span>
                      <span>
                        <strong className="text-ink">
                          {locale === 'zh' ? '先创建本地账号槽位：' : 'Create local record: '}
                        </strong>
                        {locale === 'zh'
                          ? '点击左侧按钮后，系统只会在本地数据库登记代号与备注，不会询问你的 Google 密码。'
                          : 'Creates a named account slot locally without ever asking for your Google password.'}
                      </span>
                    </li>
                    <li className="flex items-start gap-2.5">
                      <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-brand-soft font-mono text-xs font-semibold text-brand">
                        2
                      </span>
                      <span>
                        <strong className="text-ink">
                          {locale === 'zh' ? '运行一行官方 OAuth 命令：' : 'Run one OAuth CLI command: '}
                        </strong>
                        {locale === 'zh'
                          ? '下一步会生成一条命令，在服务器终端粘贴运行并完成 Google 官方授权即可。'
                          : 'Step 3 gives you a copyable command to complete official Google OAuth2.'}
                      </span>
                    </li>
                    <li className="flex items-start gap-2.5">
                      <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-brand-soft font-mono text-xs font-semibold text-brand">
                        3
                      </span>
                      <span>
                        <strong className="text-ink">
                          {locale === 'zh' ? '本地加密隔离保管：' : 'Encrypted local isolation: '}
                        </strong>
                        {locale === 'zh'
                          ? 'Token 仅以 AES-256-GCM 密文存于独立 Vault，每次调用 GPU 时在内存 tmpfs 中临时解密并立即擦除。'
                          : 'Tokens are encrypted with AES-256-GCM in Vault and wiped from tmpfs right after each call.'}
                      </span>
                    </li>
                  </ol>
                )}

                {selectedProvider === 'runpod' && (
                  <ol className="space-y-3 text-[13.5px] leading-relaxed text-secondary">
                    <li className="flex items-start gap-2.5">
                      <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-brand-soft font-mono text-xs font-semibold text-brand">
                        1
                      </span>
                      <span>
                        {locale === 'zh'
                          ? '登录 runpod.io 控制台，点击左下角 Settings → API Keys。'
                          : 'Open runpod.io console → Settings → API Keys.'}
                      </span>
                    </li>
                    <li className="flex items-start gap-2.5">
                      <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-brand-soft font-mono text-xs font-semibold text-brand">
                        2
                      </span>
                      <span>
                        {locale === 'zh'
                          ? '点击 + API Key，选择 Read & Write 权限，复制生成的 rpa_... 密钥粘贴到左侧。'
                          : 'Click + API Key (Read & Write), then copy the rpa_... key into the left field.'}
                      </span>
                    </li>
                    <li className="flex items-start gap-2.5">
                      <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-brand-soft font-mono text-xs font-semibold text-brand">
                        3
                      </span>
                      <span>
                        {locale === 'zh'
                          ? '任务结束后会自动销毁临时 Pod，避免忘记关机持续扣费。'
                          : 'Ephemeral pods are automatically terminated once each job finishes.'}
                      </span>
                    </li>
                  </ol>
                )}

                {selectedProvider === 'ssh' && (
                  <div className="space-y-2.5 text-[13.5px] leading-relaxed text-secondary">
                    <p>
                      {locale === 'zh'
                        ? '为了避免服务器 SSH 私钥经过浏览器内存或 HTTP 请求，Colab.casa 故意不提供网页上传私钥表单。'
                        : 'To keep SSH private keys out of the browser, Colab.casa imports SSH nodes directly on the host CLI.'}
                    </p>
                    <p>
                      {locale === 'zh'
                        ? '左侧已按你填写的 IP 与路径实时拼好 ssh.json 和导入命令，直接在宿主机终端复制执行即可。'
                        : 'Use the auto-generated ssh.json and CLI command on the left, then click refresh.'}
                    </p>
                  </div>
                )}

                {selectedProvider === 'mock' && (
                  <div className="space-y-2.5 text-[13.5px] leading-relaxed text-secondary">
                    <p>
                      {locale === 'zh'
                        ? '当前控制平面以 --provider-mode mock 启动，模拟算力账号开箱即带 1000 CU 虚拟余额。'
                        : 'The control plane is running in --provider-mode mock with 1000 virtual CU.'}
                    </p>
                    <p>
                      {locale === 'zh'
                        ? '你可以放心测试创建端点、发送 Embedding / Chat 请求、跑模板任务，完全不会产生任何云端费用。'
                        : 'Safely test endpoints, embeddings, chat, and template jobs with zero cloud spend.'}
                    </p>
                  </div>
                )}
              </Card>
            </div>
          )}

          {/* ---------- STEP 3: POST-REGISTER AUTH & LIVE VERIFY ---------- */}
          {wizardStep === 3 && liveCreatedAccount && (
            <Card className="p-6 space-y-5 animate-panel" data-testid="acc-step3-verify">
              <div className="flex flex-wrap items-start justify-between gap-4 border-b border-hairline pb-4">
                <div className="flex items-start gap-3">
                  <CheckCircle className="h-6 w-6 text-ok shrink-0 mt-0.5" weight="fill" />
                  <div>
                    <h2 className="text-base font-semibold text-ink">
                      {liveCreatedAccount.provider === 'colab'
                        ? locale === 'zh'
                          ? `账号记录 ${liveCreatedAccount.id} 已登记 · 还差最后一步 OAuth 授权`
                          : `Account ${liveCreatedAccount.id} registered · Complete OAuth next`
                        : locale === 'zh'
                          ? `算力账号 ${liveCreatedAccount.id} 已登记并就绪`
                          : `Account ${liveCreatedAccount.id} is ready`}
                    </h2>
                    <p className="mt-0.5 text-sm text-secondary">
                      {liveCreatedAccount.label} · {liveCreatedAccount.provider} ·{' '}
                      {locale === 'zh' ? '当前余额：' : 'Balance: '}
                      <span className="font-mono font-semibold text-ink">
                        {liveCreatedAccount.cu_balance !== null
                          ? `${liveCreatedAccount.cu_balance.toFixed(2)} CU`
                          : locale === 'zh'
                            ? '待同步'
                            : 'Pending sync'}
                      </span>
                    </p>
                  </div>
                </div>
                <Badge tone={statusToTone(liveCreatedAccount.status)} mono={false}>
                  {formatAccountStatus(liveCreatedAccount.status, locale)}
                </Badge>
              </div>

              {liveCreatedAccount.provider === 'colab' && (
                <div className="rounded-xl border border-brand-border bg-brand-soft/50 p-4 space-y-3">
                  <div className="text-sm font-semibold text-ink">
                    {locale === 'zh'
                      ? '在运行 Colab.casa 的终端粘贴执行此命令，完成 Google 官方 OAuth2 授权：'
                      : 'Run this command in your Colab.casa host terminal to complete Google OAuth2:'}
                  </div>
                  <div className="flex items-center gap-2">
                    <code className="flex-1 truncate rounded-xl border border-hairline bg-surface px-3.5 py-2.5 font-mono text-sm text-ink">
                      {`colab-casa accounts auth ${liveCreatedAccount.id}`}
                    </code>
                    <Button
                      variant="primary"
                      onClick={() =>
                        copyText(
                          `colab-casa accounts auth ${liveCreatedAccount.id}`,
                          'step3-colab'
                        )
                      }
                    >
                      {copiedTag === 'step3-colab' ? (
                        <Check className="h-4 w-4" />
                      ) : (
                        <Copy className="h-4 w-4" />
                      )}
                      {copiedTag === 'step3-colab'
                        ? locale === 'zh'
                          ? '已复制'
                          : 'Copied'
                        : locale === 'zh'
                          ? '复制授权命令'
                          : 'Copy Command'}
                    </Button>
                  </div>
                  <p className="text-xs text-secondary">
                    {locale === 'zh'
                      ? '终端会打印一个 Google 授权链接 → 在浏览器打开确认并复制授权码回终端回车 → 再点下方「立即同步余额验证」。'
                      : 'Open the printed Google OAuth URL → paste the code back into your terminal → click Verify Balance below.'}
                  </p>
                </div>
              )}

              <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                <div className="flex flex-wrap items-center gap-2">
                  <Button
                    variant="primary"
                    data-testid="acc-step3-sync-btn"
                    disabled={syncingId === liveCreatedAccount.id}
                    onClick={() => void handleSyncUsage(liveCreatedAccount.id)}
                  >
                    <ArrowsClockwise
                      className={`h-4 w-4 ${syncingId === liveCreatedAccount.id ? 'animate-spin' : ''}`}
                    />
                    {liveCreatedAccount.provider === 'colab'
                      ? locale === 'zh'
                        ? '我已完成授权，立即同步余额验证'
                        : 'Verify Auth & Sync Balance'
                      : locale === 'zh'
                        ? '同步一次余额验证连通性'
                        : 'Sync Balance Now'}
                  </Button>

                  <Button
                    variant="secondary"
                    onClick={() => onNavigate('endpoints')}
                  >
                    {locale === 'zh' ? '去创建按需模型端点 →' : 'Create Model Endpoint →'}
                  </Button>
                  <Button
                    variant="ghost"
                    onClick={() => onNavigate('quickstart')}
                  >
                    {locale === 'zh' ? '去快速开始' : 'Go to Quick Start'}
                  </Button>
                </div>

                <Button
                  variant="ghost"
                  onClick={() => {
                    setUserToggledTab(true);
                    setActiveTab('list');
                  }}
                >
                  {locale === 'zh' ? '查看已登记账号' : 'View All Accounts'}
                </Button>
              </div>
            </Card>
          )}
        </div>
      )}
    </div>
  );
};

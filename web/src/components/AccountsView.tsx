import {
  ArrowLeft,
  ArrowRight,
  ArrowsClockwise,
  Check,
  CheckCircle,
  Cloud,
  Copy,
  Cpu,
  Globe,
  Key,
  Lightning,
  Lock,
  Plus,
  RocketLaunch,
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
import {
  formatAccountBalance,
  providerSupportsEndpoints,
  resolveBillingUnit,
  summarizeBalancesByUnit,
} from '../lib/billing';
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
type RegionFilter = 'all' | 'cn' | 'global' | 'local';

interface ProviderMeta {
  id: string;
  region: Exclude<RegionFilter, 'all'>;
  billingLabelZh: string;
  billingLabelEn: string;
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
  supportsEndpointsDefault: boolean;
  supportsUsageDefault: boolean;
}

const PROVIDER_CATALOG: ReadonlyArray<ProviderMeta> = [
  {
    id: 'colab',
    region: 'global',
    billingLabelZh: 'CU 订阅额度',
    billingLabelEn: 'CU Subscription',
    titleZh: 'Google Colab 订阅算力',
    titleEn: 'Google Colab Subscription',
    badgeZh: '海外 · 订阅首选',
    badgeEn: 'Global · Recommended',
    badgeTone: 'brand',
    summaryZh: '复用 Google AI Pro / Ultra 订阅附带的 Compute Units，按需唤醒、闲置自动释放。',
    summaryEn: 'Use Compute Units bundled with Google AI Pro / Ultra; auto-releases when idle.',
    securityZh: '官方 OAuth2 终端授权 · Token AES-256-GCM 加密存本机 Vault，不接触密码',
    securityEn: 'Official OAuth2 CLI auth · AES-256-GCM encrypted in local Vault',
    defaultGpus: ['T4', 'L4', 'G4', 'A100'],
    defaultId: 'my-colab',
    defaultLabelZh: '我的 Google Colab Pro',
    defaultLabelEn: 'My Google Colab Pro',
    supportsEndpointsDefault: true,
    supportsUsageDefault: true,
  },
  {
    id: 'compshare',
    region: 'cn',
    billingLabelZh: '人民币按量 (CNY)',
    billingLabelEn: 'CNY Pay-as-you-go',
    titleZh: '优云智算 CompShare',
    titleEn: 'CompShare (UCloud GPU)',
    badgeZh: '国内 · 官方 CLI',
    badgeEn: 'China · Official CLI',
    badgeTone: 'brand',
    summaryZh: '国内直连低延迟，默认强制 --no-us3 --no-cfs 避免额外月付盘，支持按最高单价限价开卡。',
    summaryEn: 'Direct China GPU cloud with official CLI, --no-us3 --no-cfs guardrails, and max-price caps.',
    securityZh: '公私钥对加密存本机 Vault · 每次调用隔离 tmpfs HOME，不污染宿主 ~/.config',
    securityEn: 'API keypair encrypted in Vault · isolated tmpfs HOME per CLI invocation',
    defaultGpus: ['RTX4090', 'L40S', 'A100', 'H100', 'H200'],
    defaultId: 'my-compshare',
    defaultLabelZh: '优云智算 GPU',
    defaultLabelEn: 'CompShare China GPU',
    supportsEndpointsDefault: true,
    supportsUsageDefault: false,
  },
  {
    id: 'autodl',
    region: 'cn',
    billingLabelZh: '人民币按量 (CNY)',
    billingLabelEn: 'CNY Pay-as-you-go',
    titleZh: 'AutoDL 弹性算力',
    titleEn: 'AutoDL Elastic GPU',
    badgeZh: '国内 · 高性价比',
    badgeEn: 'China · Elastic',
    badgeTone: 'neutral',
    summaryZh: '国内主流性价比 GPU 平台，支持现金余额与代金券分离展示、两段式停机释放防漏扣费。',
    summaryEn: 'Popular China GPU cloud with separate cash/voucher balance and fail-closed two-phase release.',
    securityZh: '仅支持 OpenSSH 私钥免密登录 · 禁止 root_password/sshpass，仅放行 *.autodl.com',
    securityEn: 'Strict OpenSSH key-only auth · strips root_password & allowlists *.autodl.com',
    defaultGpus: ['RTX4090', 'RTX3090', 'L40S', 'A100', 'H100'],
    defaultId: 'my-autodl',
    defaultLabelZh: 'AutoDL 弹性算力',
    defaultLabelEn: 'AutoDL Elastic GPU',
    supportsEndpointsDefault: true,
    supportsUsageDefault: true,
  },
  {
    id: 'kaggle',
    region: 'global',
    billingLabelZh: '免费周配额',
    billingLabelEn: 'Free Weekly Quota',
    titleZh: 'Kaggle Kernels',
    titleEn: 'Kaggle Kernels (Batch)',
    badgeZh: '免费额度 · 仅批处理',
    badgeEn: 'Free Quota · Batch Only',
    badgeTone: 'ok',
    summaryZh: '利用 Kaggle 免费周 GPU/TPU 配额跑离线 Embedding、评测与转写；强制私有脚本，不支持常驻端点。',
    summaryEn: 'Run private offline batch jobs on Kaggle free weekly GPU/TPU quota; not for persistent endpoints.',
    securityZh: '强制 is_private=true · kaggle.json 在 tmpfs 0600 解封，输入限 8 MB 打包',
    securityEn: 'Hardcoded is_private=true · tmpfs 0600 kaggle.json & 8 MB input bundle cap',
    defaultGpus: ['T4', 'L4', 'RTXPRO6000', 'TPU_V5E8'],
    defaultId: 'my-kaggle',
    defaultLabelZh: 'Kaggle 免费批处理',
    defaultLabelEn: 'Kaggle Free Batch',
    supportsEndpointsDefault: false,
    supportsUsageDefault: false,
  },
  {
    id: 'modal',
    region: 'global',
    billingLabelZh: '美元按秒 (USD)',
    billingLabelEn: 'USD Per-Second',
    titleZh: 'Modal Serverless GPU',
    titleEn: 'Modal Sandbox GPU',
    badgeZh: '海外 · 秒级弹性',
    badgeEn: 'Global · Serverless',
    badgeTone: 'neutral',
    summaryZh: '秒级冷启动按秒计费，支持 idle_timeout 自动休眠与高上限任务超时，适合突发大模型与按需 API。',
    summaryEn: 'Sub-second Serverless GPUs billed per second with idle auto-sleep and explicit terminate.',
    securityZh: 'Token ID/Secret 隔离环境变量注入 · 绝不读写宿主 ~/.modal.toml',
    securityEn: 'Isolated env-var tokens per sandbox call · never touches host ~/.modal.toml',
    defaultGpus: ['T4', 'L4', 'A10G', 'L40S', 'A100', 'H100'],
    defaultId: 'my-modal',
    defaultLabelZh: 'Modal 按秒算力',
    defaultLabelEn: 'Modal Serverless GPU',
    supportsEndpointsDefault: true,
    supportsUsageDefault: false,
  },
  {
    id: 'runpod',
    region: 'global',
    billingLabelZh: '美元按秒 (USD)',
    billingLabelEn: 'USD Per-Second',
    titleZh: 'RunPod 按量云 GPU',
    titleEn: 'RunPod On-Demand GPU',
    badgeZh: '海外 · 按量 Pod',
    badgeEn: 'Global · On-Demand',
    badgeTone: 'neutral',
    summaryZh: '按秒计费云端 Pod，无 Colab 会话时长或空闲回收限制，适合长任务微调与高吞吐批处理。',
    summaryEn: 'Per-second cloud GPUs without Colab idle limits; ideal for long batch & fine-tuning.',
    securityZh: 'rpa_... API Key 加密落盘本地 Vault · 绝不入 SQLite 或回传前端',
    securityEn: 'rpa_... API key encrypted straight into local Vault; never stored in SQLite',
    defaultGpus: ['L4', 'RTX4090', 'A100', 'H100'],
    defaultId: 'my-runpod',
    defaultLabelZh: 'RunPod 云端算力',
    defaultLabelEn: 'RunPod Cloud GPU',
    supportsEndpointsDefault: true,
    supportsUsageDefault: true,
  },
  {
    id: 'ssh',
    region: 'local',
    billingLabelZh: '自有节点 (零云费)',
    billingLabelEn: 'Self-Hosted ($0 Cloud)',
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
    supportsEndpointsDefault: true,
    supportsUsageDefault: false,
  },
  {
    id: 'mock',
    region: 'local',
    billingLabelZh: 'CU 模拟演练',
    billingLabelEn: 'CU Sandbox',
    titleZh: '本地 Mock 模拟算力',
    titleEn: 'Local Mock Provider',
    badgeZh: '零扣费演练',
    badgeEn: 'Zero-Cost Sandbox',
    badgeTone: 'ok',
    summaryZh: '仅在 Mock 沙箱模式下可用：不连真卡、不扣真实费用，用于 10 秒走通任务与按需端点全链路。',
    summaryEn: 'Available in mock mode: simulates GPUs & CU without touching real cloud quotas.',
    securityZh: '纯本机内存模拟 · 无需外部凭据，立即可用',
    securityEn: 'Local in-memory simulator · no external credentials required',
    defaultGpus: ['CPU', 'T4', 'L4', 'A100'],
    defaultId: 'mock-sandbox',
    defaultLabelZh: '本地模拟演练账号',
    defaultLabelEn: 'Local Mock Sandbox',
    supportsEndpointsDefault: true,
    supportsUsageDefault: true,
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
  if (provider === 'colab' || provider === 'compshare') {
    return 'bg-brand-soft text-brand border-brand-border';
  }
  if (provider === 'mock' || provider === 'kaggle') {
    return 'bg-ok-soft text-ok border-ok/25';
  }
  if (provider === 'autodl' || provider === 'modal' || provider === 'runpod') {
    return 'bg-subtle text-ink border-border-strong';
  }
  return 'bg-subtle text-secondary border-hairline';
}

function renderProviderIcon(provider: string) {
  if (provider === 'colab') return <Lightning className="h-4 w-4" weight="duotone" />;
  if (provider === 'compshare' || provider === 'autodl') {
    return <RocketLaunch className="h-4 w-4" weight="duotone" />;
  }
  if (provider === 'kaggle' || provider === 'modal') {
    return <Globe className="h-4 w-4" weight="duotone" />;
  }
  if (provider === 'runpod') return <Cloud className="h-4 w-4" weight="duotone" />;
  if (provider === 'ssh') return <TerminalWindow className="h-4 w-4" weight="duotone" />;
  return <Cpu className="h-4 w-4" weight="duotone" />;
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
  onNavigate,
}) => {
  const [userToggledTab, setUserToggledTab] = useState(false);
  const [activeTab, setActiveTab] = useState<AccountPageTab>(() =>
    accounts.length > 0 ? 'list' : 'add'
  );
  const [wizardStep, setWizardStep] = useState<WizardStep>(1);
  const [regionFilter, setRegionFilter] = useState<RegionFilter>('all');

  useEffect(() => {
    if (isLoading || userToggledTab) return;
    setActiveTab(accounts.length > 0 ? 'list' : 'add');
  }, [accounts.length, isLoading, userToggledTab]);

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
        metered: live ? live.supports_usage_query : meta.supportsUsageDefault,
        supportsEndpoints: live
          ? providerSupportsEndpoints(meta.id, providers)
          : meta.supportsEndpointsDefault,
      };
    });
  }, [providers, enabledProviderSet]);

  const filteredStep1Providers = useMemo(() => {
    if (regionFilter === 'all') return visibleProviders;
    return visibleProviders.filter((p) => p.region === regionFilter);
  }, [visibleProviders, regionFilter]);

  const defaultProviderId = useMemo(() => {
    if (enabledProviderSet.has('colab')) return 'colab';
    if (providers.length > 0) return providers[0].name;
    return 'colab';
  }, [enabledProviderSet, providers]);

  // Shared Step 2 fields
  const [selectedProvider, setSelectedProvider] = useState<string>(defaultProviderId);
  const [accId, setAccId] = useState(() => makeUniqueAccountId('my-colab', accounts));
  const [accLabel, setAccLabel] = useState(
    locale === 'zh' ? '我的 Google Colab Pro' : 'My Google Colab Pro'
  );
  const [showSecret, setShowSecret] = useState(false);

  // RunPod
  const [runpodKey, setRunpodKey] = useState('');

  // CompShare (优云智算)
  const [csPublicKey, setCsPublicKey] = useState('');
  const [csPrivateKey, setCsPrivateKey] = useState('');
  const [csRegion, setCsRegion] = useState('cn-wlcb');
  const [csMaxPrice, setCsMaxPrice] = useState('');
  const [csPreferMirror, setCsPreferMirror] = useState(true);

  // AutoDL
  const [autodlToken, setAutodlToken] = useState('');
  const [autodlRegion, setAutodlRegion] = useState('west-B');
  const [autodlSshPem, setAutodlSshPem] = useState('');
  const [autodlPreferMirror, setAutodlPreferMirror] = useState(true);

  // Kaggle
  const [kaggleUsername, setKaggleUsername] = useState('');
  const [kaggleApiKey, setKaggleApiKey] = useState('');
  const [kaggleInternet, setKaggleInternet] = useState(true);

  // Modal
  const [modalTokenId, setModalTokenId] = useState('');
  const [modalTokenSecret, setModalTokenSecret] = useState('');
  const [modalAppName, setModalAppName] = useState('gpu-boats');
  const [modalIdleSec, setModalIdleSec] = useState('300');
  const [modalMaxSec, setModalMaxSec] = useState('7500');

  // SSH local template builder (never sent over HTTP)
  const [sshHost, setSshHost] = useState('192.168.1.50');
  const [sshPort, setSshPort] = useState('22');
  const [sshUser, setSshUser] = useState('ubuntu');
  const [sshKeyPath, setSshKeyPath] = useState('~/.ssh/id_ed25519');
  const sshWorkDir = '/home/ubuntu/.cache/gpu-boats-sessions';

  // Step 3 & ledger states
  const [createdAccount, setCreatedAccount] = useState<AccountRecord | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [syncingIds, setSyncingIds] = useState<Set<string>>(() => new Set());
  const [unfreezingIds, setUnfreezingIds] = useState<Set<string>>(() => new Set());
  const [usageSnapshots, setUsageSnapshots] = useState<Record<string, UsageSnapshot>>({});
  const [expandedAuthAccId, setExpandedAuthAccId] = useState<string | null>(null);
  const [expandedProxyAccId, setExpandedProxyAccId] = useState<string | null>(null);
  const [proxyDraftByAcc, setProxyDraftByAcc] = useState<Record<string, string>>({});
  const [savingProxyAccId, setSavingProxyAccId] = useState<string | null>(null);
  const [copiedTag, setCopiedTag] = useState<string | null>(null);

  const accountsPagination = useClientPagination(accounts, 10, TABLE_PAGE_SIZES);

  const currentProviderMeta =
    visibleProviders.find((p) => p.id === selectedProvider) ?? visibleProviders[0];

  const cleanId = sanitizeAccountId(accId);
  const idAlreadyTaken = useMemo(
    () => Boolean(cleanId) && accounts.some((a) => a.id === cleanId),
    [accounts, cleanId]
  );

  const resetProviderSecrets = () => {
    setShowSecret(false);
    setRunpodKey('');
    setCsPublicKey('');
    setCsPrivateKey('');
    setCsMaxPrice('');
    setAutodlToken('');
    setAutodlSshPem('');
    setKaggleUsername('');
    setKaggleApiKey('');
    setModalTokenId('');
    setModalTokenSecret('');
  };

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
    resetProviderSecrets();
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
    resetProviderSecrets();
  };

  const missingCredentialReason = useMemo(() => {
    if (selectedProvider === 'runpod' && runpodKey.trim().length < 8) {
      return locale === 'zh' ? '请填写 RunPod API Key' : 'Enter RunPod API key';
    }
    if (selectedProvider === 'compshare') {
      if (csPublicKey.trim().length < 6 || csPrivateKey.trim().length < 6) {
        return locale === 'zh'
          ? '请填写优云智算 Public Key 与 Private Key'
          : 'Enter CompShare Public & Private keys';
      }
      if (csMaxPrice.trim()) {
        const parsedPrice = Number(csMaxPrice.trim());
        if (!Number.isFinite(parsedPrice) || parsedPrice <= 0) {
          return locale === 'zh'
            ? '最高小时单价必须为大于 0 的数字'
            : 'Max hourly price must be a positive number';
        }
      }
    }
    if (selectedProvider === 'autodl') {
      if (autodlToken.trim().length < 8) {
        return locale === 'zh' ? '请填写 AutoDL API Token' : 'Enter AutoDL API Token';
      }
      if (!autodlSshPem.includes('PRIVATE KEY-----')) {
        return locale === 'zh'
          ? 'AutoDL 必须配置 OpenSSH 私钥（PEM 格式）'
          : 'AutoDL requires an OpenSSH PEM private key';
      }
    }
    if (selectedProvider === 'kaggle') {
      if (!kaggleUsername.trim() || kaggleApiKey.trim().length < 8) {
        return locale === 'zh'
          ? '请填写 Kaggle 用户名与 API Key'
          : 'Enter Kaggle username and API key';
      }
    }
    if (selectedProvider === 'modal') {
      if (modalTokenId.trim().length < 8 || modalTokenSecret.trim().length < 8) {
        return locale === 'zh'
          ? '请填写 Modal Token ID 与 Token Secret'
          : 'Enter Modal Token ID & Secret';
      }
    }
    return null;
  }, [
    selectedProvider,
    runpodKey,
    csPublicKey,
    csPrivateKey,
    csMaxPrice,
    autodlToken,
    autodlSshPem,
    kaggleUsername,
    kaggleApiKey,
    modalTokenId,
    modalTokenSecret,
    locale,
  ]);

  const buildCredentialsPayload = (): Record<string, unknown> | undefined => {
    if (selectedProvider === 'runpod') {
      return { api_key: runpodKey.trim() };
    }
    if (selectedProvider === 'compshare') {
      const payload: Record<string, unknown> = {
        public_key: csPublicKey.trim(),
        private_key: csPrivateKey.trim(),
        region: csRegion.trim() || 'cn-wlcb',
        prefer_modelscope_mirror: csPreferMirror,
      };
      if (csMaxPrice.trim()) {
        const parsedPrice = Number(csMaxPrice.trim());
        if (Number.isFinite(parsedPrice) && parsedPrice > 0) {
          payload.max_price = parsedPrice;
        }
      }
      return payload;
    }
    if (selectedProvider === 'autodl') {
      return {
        api_token: autodlToken.trim(),
        region_sign: autodlRegion.trim() || 'west-B',
        ssh_private_key_pem: autodlSshPem.trim(),
        prefer_modelscope_mirror: autodlPreferMirror,
      };
    }
    if (selectedProvider === 'kaggle') {
      return {
        username: kaggleUsername.trim(),
        api_key: kaggleApiKey.trim(),
        enable_internet: kaggleInternet,
      };
    }
    if (selectedProvider === 'modal') {
      return {
        token_id: modalTokenId.trim(),
        token_secret: modalTokenSecret.trim(),
        app_name: modalAppName.trim() || 'gpu-boats',
        idle_timeout_seconds: Number(modalIdleSec) || 300,
        max_timeout_seconds: Number(modalMaxSec) || 7500,
      };
    }
    return undefined;
  };

  const handleRegisterAccount = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!hasAdminScope) {
      onNotify(
        'danger',
        locale === 'zh'
          ? '接入算力平台需要 admin 作用域，请使用 .bootstrap_api_key 连接。'
          : 'Adding platforms requires admin scope.'
      );
      return;
    }
    if (!cleanId || !accLabel.trim()) {
      onNotify(
        'danger',
        locale === 'zh'
          ? '请填写合法的平台代号和备注名称。'
          : 'Please enter a valid account ID and label.'
      );
      return;
    }
    if (idAlreadyTaken) {
      onNotify(
        'danger',
        locale === 'zh'
          ? `代号 ${cleanId} 已存在，请换一个代号。`
          : `Account ID ${cleanId} already exists.`
      );
      return;
    }
    if (missingCredentialReason) {
      onNotify('danger', missingCredentialReason);
      return;
    }

    setSubmitting(true);
    try {
      const creds = buildCredentialsPayload();
      const created = await client.createAccount(
        cleanId,
        accLabel.trim(),
        selectedProvider,
        creds
      );
      resetProviderSecrets();
      setCreatedAccount(created);
      setWizardStep(3);
      onNotify(
        'ok',
        locale === 'zh'
          ? selectedProvider === 'colab'
            ? `平台记录 ${created.id} 已登记，请按第 3 步执行一次 OAuth 授权`
            : `算力平台 ${created.id}（${selectedProvider}）已加密接入并就绪`
          : `Platform ${created.id} registered (${selectedProvider})`
      );
      await onRefresh();
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  const handleSyncUsage = async (acc: AccountRecord) => {
    setSyncingIds((prev) => {
      const next = new Set(prev);
      next.add(acc.id);
      return next;
    });
    try {
      const snap = await client.syncUsage(acc.id);
      setUsageSnapshots((prev) => ({ ...prev, [acc.id]: snap }));
      const formatted =
        snap.billing_unit &&
        providers.find((p) => p.name === acc.provider)?.supports_usage_query === false
          ? locale === 'zh'
            ? `连通正常（活跃实例 ${snap.active_assignments}）`
            : `Connected (${snap.active_assignments} active)`
          : formatAccountBalance(
              {
                ...acc,
                cu_balance: snap.cu_balance,
                billing_unit: snap.billing_unit ?? acc.billing_unit,
                voucher_balance: snap.voucher_balance ?? acc.voucher_balance,
              },
              providers,
              locale
            );
      onNotify(
        'ok',
        locale === 'zh'
          ? `已同步 ${acc.id} 最新状态：${formatted}`
          : `Synced ${acc.id}: ${formatted}`
      );
      await onRefresh();
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setSyncingIds((prev) => {
        const next = new Set(prev);
        next.delete(acc.id);
        return next;
      });
    }
  };

  const handleSaveAccountProxy = async (accountIdToUpdate: string, proxyUrl: string | null) => {
    setSavingProxyAccId(accountIdToUpdate);
    try {
      const updated = await client.updateAccountProxy(accountIdToUpdate, proxyUrl);
      setProxyDraftByAcc((prev) => ({ ...prev, [accountIdToUpdate]: '' }));
      onNotify(
        'ok',
        updated.assign_proxy_configured
          ? locale === 'zh'
            ? `已保存 ${accountIdToUpdate} 加密出口代理 (${updated.assign_proxy_hint || 'configured'})`
            : `Saved encrypted egress proxy for ${accountIdToUpdate} (${updated.assign_proxy_hint || 'configured'})`
          : locale === 'zh'
            ? `已清除 ${accountIdToUpdate} 出口代理，恢复直连`
            : `Cleared egress proxy for ${accountIdToUpdate} (direct mode)`
      );
      await onRefresh();
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setSavingProxyAccId(null);
    }
  };

  const handleUnfreeze = async (accountIdToUnfreeze: string) => {
    setUnfreezingIds((prev) => {
      const next = new Set(prev);
      next.add(accountIdToUnfreeze);
      return next;
    });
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
      setUnfreezingIds((prev) => {
        const next = new Set(prev);
        next.delete(accountIdToUnfreeze);
        return next;
      });
    }
  };

  const sshJsonPreview = useMemo(() => {
    const h = sshHost.trim() || '192.168.1.50';
    const p = Number(sshPort) || 22;
    const u = sshUser.trim() || 'ubuntu';
    const keyPath = sshKeyPath.trim() || '~/.ssh/id_ed25519';
    const root = sshWorkDir.trim() || `/home/${u}/.cache/gpu-boats-sessions`;
    return [
      `python3 - <<'PY'`,
      `import json, os, pathlib, subprocess`,
      `host, port, user = ${JSON.stringify(h)}, ${p}, ${JSON.stringify(u)}`,
      `key = pathlib.Path(os.path.expanduser(${JSON.stringify(keyPath)})).read_text(encoding='utf-8')`,
      `kh = subprocess.check_output(['ssh-keyscan', '-p', str(port), '-t', 'ed25519', host], text=True).strip()`,
      `fp = subprocess.check_output(['ssh-keygen', '-lf', '-'], input=kh + '\\n', text=True).strip()`,
      `print('Verify host fingerprint against provider console before importing:', fp)`,
      `payload = json.dumps({`,
      `    'host': host, 'port': port, 'user': user,`,
      `    'private_key_pem': key, 'known_hosts': kh,`,
      `    'remote_root': ${JSON.stringify(root)}, 'python_bin': 'python3',`,
      `}, indent=2)`,
      `fd = os.open('ssh.json', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)`,
      `with os.fdopen(fd, 'w', encoding='utf-8') as f: f.write(payload)`,
      `print('Created 0600 ssh.json exclusively (delete after import)')`,
      `PY`,
    ].join('\n');
  }, [sshHost, sshPort, sshUser, sshKeyPath, sshWorkDir]);

  const sshCliCmd = `gpu-boats accounts create ${cleanId || 'my-gpu-box'} "${accLabel.trim() || 'Local GPU'}" --provider ssh --credentials-file ssh.json && rm -f ssh.json`;

  const groupedBalances = useMemo(
    () => summarizeBalancesByUnit(accounts, providers, locale, 2),
    [accounts, providers, locale]
  );

  const liveCreatedAccount = createdAccount
    ? accounts.find((a) => a.id === createdAccount.id) ?? createdAccount
    : null;

  const liveCreatedSupportsEndpoints = liveCreatedAccount
    ? providerSupportsEndpoints(liveCreatedAccount.provider, providers)
    : true;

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
                ? '统一管理国内与海外云端 GPU 及自有节点；各币种与配额独立核算，所有凭据均以 AES-256-GCM 加密存在本机 Vault'
                : 'Manage domestic, global, and self-hosted GPU platforms; currencies stay grouped cleanly and encrypted in local Vault'
              : locale === 'zh'
                ? '按三步选好算力平台、加密登记并验证；支持 Colab、优云智算、AutoDL、Kaggle、Modal、RunPod 与自有 SSH'
                : '3-step onboarding for Colab, CompShare, AutoDL, Kaggle, Modal, RunPod, and self-hosted SSH'}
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
          TAB 1: CONNECTED PLATFORMS LEDGER
         ===================================================================== */}
      {activeTab === 'list' && (
        <div className="space-y-4 animate-panel" data-testid="acc-list-panel">
          <Card className="overflow-hidden">
            {/* Ledger Top Strip — Strictly Unit-Grouped Balances */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline px-5 py-3.5">
              <div className="flex flex-wrap items-center gap-2.5 text-sm">
                <span className="font-semibold text-ink">
                  {locale === 'zh'
                    ? `已接入 ${accounts.length} 个算力平台账号`
                    : `${accounts.length} Connected Platform Accounts`}
                </span>
                {accounts.length > 0 && groupedBalances.summaryText && (
                  <>
                    <span className="text-muted">·</span>
                    <span
                      data-testid="acc-grouped-balance"
                      className="font-mono text-[13px] text-ok font-medium tabular"
                    >
                      {groupedBalances.summaryText}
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
                    ? '支持 Google Colab、优云智算、AutoDL、Kaggle、Modal、RunPod 与自有 SSH GPU 节点。'
                    : 'Connect Google Colab, CompShare, AutoDL, Kaggle, Modal, RunPod, or self-hosted SSH.'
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
                    const proxyExpanded = expandedProxyAccId === acc.id;
                    const authCmd = `gpu-boats accounts auth ${acc.id}`;
                    const provInfo = providers.find((p) => p.name === acc.provider);
                    const supportsEndpoints = providerSupportsEndpoints(acc.provider, providers);
                    const unit = resolveBillingUnit(acc, providers);
                    const canQueryBalance = provInfo ? provInfo.supports_usage_query : true;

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
                                {!supportsEndpoints && (
                                  <Badge tone="neutral" mono={false}>
                                    {locale === 'zh' ? '仅批处理' : 'Batch Only'}
                                  </Badge>
                                )}
                                {acc.provider === 'colab' && (
                                  <Badge
                                    tone={acc.assign_proxy_configured ? 'brand' : 'neutral'}
                                    mono={false}
                                  >
                                    {acc.assign_proxy_configured
                                      ? `${locale === 'zh' ? '代理出口' : 'Proxy'}: ${acc.assign_proxy_hint || 'configured'}`
                                      : locale === 'zh'
                                        ? '直连出口'
                                        : 'Direct Egress'}
                                  </Badge>
                                )}
                              </div>

                              <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-xs text-muted tabular">
                                <span>
                                  {unit === 'FREE_QUOTA' || unit === 'SELF_HOSTED'
                                    ? locale === 'zh'
                                      ? '计费模式：'
                                      : 'Billing: '
                                    : locale === 'zh'
                                      ? '可用余额：'
                                      : 'Balance: '}
                                  <strong className="text-ink font-semibold">
                                    {formatAccountBalance(acc, providers, locale, 2)}
                                  </strong>
                                </span>
                                {acc.provider === 'colab' && acc.assign_limit_1h != null && (
                                  <span
                                    title={
                                      locale === 'zh'
                                        ? '防封保护：账号级 assign 滑动窗口调用计数'
                                        : 'Anti-ban guard: per-account assign sliding-window usage'
                                    }
                                  >
                                    · {locale === 'zh' ? '防封配额' : 'Assign'}:{' '}
                                    <strong
                                      className={
                                        (acc.assign_attempts_1h ?? 0) >= acc.assign_limit_1h
                                          ? 'text-danger'
                                          : 'text-ink'
                                      }
                                    >
                                      {acc.assign_attempts_1h ?? 0}/{acc.assign_limit_1h}
                                    </strong>{' '}
                                    (1h) · {acc.assign_attempts_24h ?? 0}/{acc.assign_limit_24h ?? 40} (24h)
                                  </span>
                                )}
                                {snap && (
                                  <>
                                    <span>
                                      · {new Date(snap.sampled_at * 1000).toLocaleTimeString()}
                                    </span>
                                    {snap.usage_rate_per_hr !== null &&
                                      snap.usage_rate_per_hr > 0 && (
                                        <span>
                                          · {snap.usage_rate_per_hr.toFixed(2)} {unit}/hr
                                        </span>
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

                            {acc.provider === 'colab' && hasAdminScope && (
                              <Button
                                variant="ghost"
                                size="sm"
                                data-testid={`acc-proxy-toggle-${acc.id}`}
                                onClick={() =>
                                  setExpandedProxyAccId((cur) =>
                                    cur === acc.id ? null : acc.id
                                  )
                                }
                              >
                                <Globe className="h-3.5 w-3.5" />
                                {locale === 'zh' ? '出口代理' : 'Egress Proxy'}
                              </Button>
                            )}

                            <Button
                              variant="secondary"
                              size="sm"
                              disabled={syncingIds.has(acc.id)}
                              onClick={() => void handleSyncUsage(acc)}
                            >
                              <ArrowsClockwise
                                className={`h-3.5 w-3.5 ${syncingIds.has(acc.id) ? 'animate-spin text-brand' : ''}`}
                              />
                              {canQueryBalance
                                ? locale === 'zh'
                                  ? '同步余额'
                                  : 'Sync Usage'
                                : locale === 'zh'
                                  ? '检查状态'
                                  : 'Check Status'}
                            </Button>

                            {acc.status === 'frozen' && hasAdminScope && (
                              <Button
                                variant="primary"
                                size="sm"
                                disabled={unfreezingIds.has(acc.id)}
                                onClick={() => void handleUnfreeze(acc.id)}
                              >
                                <ShieldCheck className="h-3.5 w-3.5" />
                                {locale === 'zh' ? '解冻账号' : 'Unfreeze'}
                              </Button>
                            )}
                          </div>
                        </div>

                        {proxyExpanded && acc.provider === 'colab' && hasAdminScope && (
                          <div
                            data-testid={`acc-proxy-panel-${acc.id}`}
                            className="rounded-xl border border-hairline bg-canvas p-3.5 space-y-2.5 animate-panel"
                          >
                            <div className="text-xs text-secondary leading-relaxed">
                              {locale === 'zh'
                                ? '可选配置欧/美出口代理（支持 http://、https://、socks5://、socks5h://），仅注入 Colab CLI 子进程，完整代理地址与密码使用 AES-256-GCM 加密存本机 Vault，绝不入库或回显。'
                                : 'Optional outbound proxy (http/https/socks5/socks5h) injected only into Colab CLI subprocesses. Encrypted in Vault (AES-256-GCM); credentials are never stored in SQLite or returned.'}
                            </div>
                            <div className="flex flex-wrap items-center gap-2">
                              <input
                                type="password"
                                autoComplete="off"
                                value={proxyDraftByAcc[acc.id] ?? ''}
                                onChange={(e) =>
                                  setProxyDraftByAcc((prev) => ({
                                    ...prev,
                                    [acc.id]: e.target.value,
                                  }))
                                }
                                placeholder={
                                  acc.assign_proxy_hint
                                    ? `${locale === 'zh' ? '已配置' : 'Current'}: ${acc.assign_proxy_hint} (${locale === 'zh' ? '输入新地址覆盖' : 'enter new URL to replace'})`
                                    : 'socks5h://user:pass@eu-proxy.example.com:1080'
                                }
                                className="h-8 flex-1 min-w-[240px] rounded-lg border border-hairline bg-surface px-3 font-mono text-xs text-ink focus:border-brand focus:outline-none"
                              />
                              <Button
                                variant="primary"
                                size="sm"
                                disabled={
                                  savingProxyAccId === acc.id ||
                                  !(proxyDraftByAcc[acc.id] ?? '').trim()
                                }
                                onClick={() =>
                                  void handleSaveAccountProxy(
                                    acc.id,
                                    (proxyDraftByAcc[acc.id] ?? '').trim()
                                  )
                                }
                              >
                                {locale === 'zh' ? '保存代理' : 'Save Proxy'}
                              </Button>
                              {acc.assign_proxy_configured && (
                                <Button
                                  variant="secondary"
                                  size="sm"
                                  disabled={savingProxyAccId === acc.id}
                                  onClick={() => void handleSaveAccountProxy(acc.id, null)}
                                >
                                  {locale === 'zh' ? '清除代理 (直连)' : 'Clear (Direct)'}
                                </Button>
                              )}
                            </div>
                          </div>
                        )}

                        {authExpanded && (
                          <div className="rounded-xl border border-hairline bg-canvas p-3.5 space-y-2 animate-panel">
                            <div className="text-xs text-secondary">
                              {locale === 'zh'
                                ? '在运行 gpu-boats 的本机/服务器终端执行下方命令完成或刷新 Google OAuth2 授权（Token 加密存于本地 Vault）：'
                                : 'Run this command on your GPU.Boats host to complete or refresh Google OAuth2 authorization:'}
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
          TAB 2: 3-STEP GUIDED PLATFORM ONBOARDING WIZARD
         ===================================================================== */}
      {activeTab === 'add' && (
        <div className="space-y-4 animate-panel" data-testid="acc-wizard-panel">
          {/* Horizontal 3-Step Indicator */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2 sm:gap-3">
              {(
                [
                  { n: 1 as const, zh: '选算力平台', en: 'Choose Platform' },
                  { n: 2 as const, zh: '加密登记凭据', en: 'Configure & Register' },
                  { n: 3 as const, zh: '验证并开跑', en: 'Verify & Launch' },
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

            {wizardStep === 1 && (
              <div
                className="inline-flex items-center gap-1 rounded-xl border border-hairline bg-surface p-1"
                data-testid="acc-region-filter"
              >
                {(
                  [
                    { id: 'all' as const, zh: '全部', en: 'All' },
                    { id: 'cn' as const, zh: '国内平台', en: 'China' },
                    { id: 'global' as const, zh: '海外平台', en: 'Global' },
                    { id: 'local' as const, zh: '自有与模拟', en: 'Self / Mock' },
                  ] as const
                ).map((rf) => (
                  <button
                    key={rf.id}
                    type="button"
                    data-region-filter={rf.id}
                    onClick={() => setRegionFilter(rf.id)}
                    className={`rounded-lg px-2.5 py-1 text-xs font-medium transition-colors cursor-pointer ${
                      regionFilter === rf.id
                        ? 'bg-brand-soft text-brand'
                        : 'text-muted hover:text-ink'
                    }`}
                  >
                    {locale === 'zh' ? rf.zh : rf.en}
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Admin scope guard */}
          {!hasAdminScope && (
            <Card className="p-5 flex flex-wrap items-center justify-between gap-3 border-warn/30 bg-warn-soft/50">
              <div className="flex items-start gap-2.5 text-sm text-ink">
                <WarningCircle className="h-5 w-5 text-warn shrink-0 mt-0.5" weight="fill" />
                <div>
                  <div className="font-semibold">
                    {locale === 'zh'
                      ? '当前账号角色为普通成员（仅只读查看）'
                      : 'Member role has read-only access to compute platforms'}
                  </div>
                  <div className="text-secondary text-[13px] mt-0.5">
                    {locale === 'zh'
                      ? '接入或解冻算力平台凭证仅限管理员操作，请联系团队管理员完成接入。'
                      : 'Adding or unfreezing compute platforms requires an Administrator account.'}
                  </div>
                </div>
              </div>
            </Card>
          )}

          {/* ---------- STEP 1: CHOOSE PLATFORM ---------- */}
          {wizardStep === 1 && (
            <div
              className="grid grid-cols-1 md:grid-cols-2 gap-4"
              data-testid="acc-step1-providers"
            >
              {filteredStep1Providers.map((prov) => {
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
                          {renderProviderIcon(prov.id)}
                        </span>
                        <div className="flex flex-wrap items-center justify-end gap-1.5">
                          <Badge tone={prov.badgeTone} mono={false}>
                            {locale === 'zh' ? prov.badgeZh : prov.badgeEn}
                          </Badge>
                          <Badge tone="neutral" mono={false}>
                            {locale === 'zh' ? prov.billingLabelZh : prov.billingLabelEn}
                          </Badge>
                          {!prov.supportsEndpoints && (
                            <Badge tone="warn" mono={false}>
                              {locale === 'zh' ? '不支持端点' : 'No Endpoints'}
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
                        {prov.accelerators.slice(0, 6).map((g) => (
                          <span
                            key={g}
                            className="rounded-md border border-hairline bg-canvas px-2 py-0.5 font-mono text-xs text-secondary"
                          >
                            {g}
                          </span>
                        ))}
                        {prov.accelerators.length > 6 && (
                          <span className="rounded-md border border-hairline bg-canvas px-2 py-0.5 font-mono text-xs text-muted">
                            +{prov.accelerators.length - 6}
                          </span>
                        )}
                      </div>
                    </div>

                    <div className="mt-3 pt-2.5 border-t border-hairline space-y-2">
                      <div className="flex items-start gap-1.5 text-xs text-muted">
                        <Lock className="h-3.5 w-3.5 shrink-0 mt-0.5 text-ok" />
                        <span>{locale === 'zh' ? prov.securityZh : prov.securityEn}</span>
                      </div>
                      <div className="flex items-center justify-between text-[13px] font-medium text-brand">
                        <span>
                          {locale === 'zh' ? '选择此平台并配置' : 'Select & Configure'}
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
            <div
              className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start"
              data-testid="acc-step2-config"
            >
              {/* Left: Tailored Form or SSH Generator */}
              <Card className="lg:col-span-7 p-5 space-y-4">
                <div className="flex items-center justify-between gap-3 border-b border-hairline pb-3">
                  <div className="flex items-center gap-3 min-w-0">
                    <span
                      className={`inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border ${providerBadgeStyle(currentProviderMeta.id)}`}
                    >
                      {renderProviderIcon(currentProviderMeta.id)}
                    </span>
                    <div className="min-w-0">
                      <div className="text-[15px] font-semibold text-ink">
                        {locale === 'zh' ? currentProviderMeta.titleZh : currentProviderMeta.titleEn}
                      </div>
                      <div className="text-xs text-muted">
                        {locale === 'zh'
                          ? `支持加速卡：${currentProviderMeta.accelerators.join(' · ')}`
                          : `Accelerators: ${currentProviderMeta.accelerators.join(' · ')}`}
                      </div>
                    </div>
                  </div>
                  <Button variant="ghost" size="sm" onClick={() => setWizardStep(1)}>
                    <ArrowLeft className="h-3.5 w-3.5" />
                    {locale === 'zh' ? '更换平台' : 'Change'}
                  </Button>
                </div>

                {selectedProvider === 'ssh' ? (
                  /* SSH: Local CLI import generator */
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
                          {locale === 'zh'
                            ? '控制平面宿主机上的 SSH 私钥路径'
                            : 'SSH Private Key Path on Host'}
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
                            ? '① 在宿主机终端生成 0600 ssh.json（自动写入私钥 PEM 与 known_hosts 指纹）'
                            : '① Generate 0600 ssh.json on host (embeds PEM key + ssh-keyscan known_hosts)'}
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
                              ? '复制生成命令'
                              : 'Copy Script'}
                        </Button>
                      </div>
                      <pre className="overflow-x-auto rounded-xl border border-hairline bg-canvas p-3 font-mono text-xs text-ink">
                        {sshJsonPreview}
                      </pre>
                    </div>

                    <div className="space-y-2">
                      <div className="flex items-center justify-between text-[13px] font-medium text-ink">
                        <span>
                          {locale === 'zh' ? '② 在终端运行导入命令' : '② Run import command'}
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
                          ? '已在终端导入，刷新查看列表'
                          : 'Done in CLI — Refresh List'}
                      </Button>
                    </div>
                  </div>
                ) : (
                  <form className="space-y-4" onSubmit={(e) => void handleRegisterAccount(e)}>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
                      <label className="block space-y-1.5">
                        <div className="flex items-center justify-between">
                          <span className="text-sm font-medium text-ink">
                            {locale === 'zh' ? '1. 平台代号 (ID)' : '1. Account ID'}
                          </span>
                          {idAlreadyTaken && (
                            <Badge tone="warn" mono={false}>
                              {locale === 'zh' ? '已占用' : 'Exists'}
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
                      </label>

                      <label className="block space-y-1.5">
                        <span className="text-sm font-medium text-ink">
                          {locale === 'zh' ? '2. 备注名称' : '2. Display Label'}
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
                    </div>

                    {/* --- CompShare (优云智算) Fields --- */}
                    {selectedProvider === 'compshare' && (
                      <div className="space-y-3.5" data-testid="acc-fields-compshare">
                        <label className="block space-y-1.5">
                          <span className="text-sm font-medium text-ink">
                            {locale === 'zh' ? '3. CompShare Public Key' : '3. Public Key'}
                          </span>
                          <input
                            data-testid="acc-input-cs-pub"
                            value={csPublicKey}
                            onChange={(e) => setCsPublicKey(e.target.value)}
                            placeholder="compshare_pub_..."
                            className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none"
                          />
                        </label>
                        <label className="block space-y-1.5">
                          <div className="flex items-center justify-between">
                            <span className="text-sm font-medium text-ink">
                              {locale === 'zh' ? '4. CompShare Private Key' : '4. Private Key'}
                            </span>
                            <button
                              type="button"
                              onClick={() => setShowSecret((v) => !v)}
                              className="text-xs text-brand hover:underline cursor-pointer"
                            >
                              {showSecret
                                ? locale === 'zh'
                                  ? '隐藏'
                                  : 'Hide'
                                : locale === 'zh'
                                  ? '显示明文'
                                  : 'Show'}
                            </button>
                          </div>
                          <input
                            type={showSecret ? 'text' : 'password'}
                            data-testid="acc-input-cs-priv"
                            value={csPrivateKey}
                            onChange={(e) => setCsPrivateKey(e.target.value)}
                            placeholder="compshare_priv_..."
                            className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none"
                          />
                        </label>
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                          <label className="block space-y-1">
                            <span className="text-[13px] font-medium text-secondary">
                              {locale === 'zh' ? '默认地域 (Region)' : 'Default Region'}
                            </span>
                            <input
                              value={csRegion}
                              onChange={(e) => setCsRegion(e.target.value)}
                              placeholder="cn-wlcb"
                              className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none"
                            />
                          </label>
                          <label className="block space-y-1">
                            <span className="text-[13px] font-medium text-secondary">
                              {locale === 'zh'
                                ? '单卡最高限价（元/小时，可选）'
                                : 'Max Hourly Price (CNY, optional)'}
                            </span>
                            <input
                              type="number"
                              step="0.1"
                              min="0.1"
                              value={csMaxPrice}
                              onChange={(e) => setCsMaxPrice(e.target.value)}
                              placeholder="3.5"
                              className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none"
                            />
                          </label>
                        </div>
                        <label className="inline-flex items-center gap-2 text-[13px] text-secondary cursor-pointer">
                          <input
                            type="checkbox"
                            checked={csPreferMirror}
                            onChange={(e) => setCsPreferMirror(e.target.checked)}
                            className="h-4 w-4 accent-brand rounded"
                          />
                          <span>
                            {locale === 'zh'
                              ? '自动注入国内模型镜像加速（HF_ENDPOINT=https://hf-mirror.com）'
                              : 'Auto-inject China Hugging Face mirror (hf-mirror.com)'}
                          </span>
                        </label>
                      </div>
                    )}

                    {/* --- AutoDL Fields --- */}
                    {selectedProvider === 'autodl' && (
                      <div className="space-y-3.5" data-testid="acc-fields-autodl">
                        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                          <label className="block space-y-1.5 sm:col-span-2">
                            <div className="flex items-center justify-between">
                              <span className="text-sm font-medium text-ink">
                                {locale === 'zh' ? '3. AutoDL API Token' : '3. AutoDL API Token'}
                              </span>
                              <button
                                type="button"
                                onClick={() => setShowSecret((v) => !v)}
                                className="text-xs text-brand hover:underline cursor-pointer"
                              >
                                {showSecret
                                  ? locale === 'zh'
                                    ? '隐藏'
                                    : 'Hide'
                                  : locale === 'zh'
                                    ? '显示明文'
                                    : 'Show'}
                              </button>
                            </div>
                            <input
                              type={showSecret ? 'text' : 'password'}
                              data-testid="acc-input-autodl-token"
                              value={autodlToken}
                              onChange={(e) => setAutodlToken(e.target.value)}
                              placeholder="Bearer API Token..."
                              className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none"
                            />
                          </label>
                          <label className="block space-y-1.5">
                            <span className="text-sm font-medium text-ink">
                              {locale === 'zh' ? '默认区服' : 'Region'}
                            </span>
                            <input
                              value={autodlRegion}
                              onChange={(e) => setAutodlRegion(e.target.value)}
                              placeholder="west-B"
                              className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none"
                            />
                          </label>
                        </div>

                        <label className="block space-y-1.5">
                          <span className="text-sm font-medium text-ink">
                            {locale === 'zh'
                              ? '4. 配套 OpenSSH 私钥（PEM 格式，仅用于免密 SSH）'
                              : '4. OpenSSH Private Key (PEM)'}
                          </span>
                          <textarea
                            rows={3}
                            data-testid="acc-input-autodl-pem"
                            value={autodlSshPem}
                            onChange={(e) => setAutodlSshPem(e.target.value)}
                            placeholder="-----BEGIN OPENSSH PRIVATE KEY-----&#10;..."
                            className="w-full rounded-xl border border-hairline bg-canvas p-3 font-mono text-xs text-ink focus:border-brand focus:bg-surface focus:outline-none"
                          />
                          <p className="text-xs text-muted">
                            {locale === 'zh'
                              ? '请先在 AutoDL 控制台「设置 → SSH 公钥」上传对应公钥。后端自动剥离 root_password 并仅走私钥认证。'
                              : 'Upload the matching public key in AutoDL Settings first. Passwords are stripped & disabled.'}
                          </p>
                        </label>

                        <label className="inline-flex items-center gap-2 text-[13px] text-secondary cursor-pointer">
                          <input
                            type="checkbox"
                            checked={autodlPreferMirror}
                            onChange={(e) => setAutodlPreferMirror(e.target.checked)}
                            className="h-4 w-4 accent-brand rounded"
                          />
                          <span>
                            {locale === 'zh'
                              ? '自动注入国内模型镜像加速（HF_ENDPOINT=https://hf-mirror.com）'
                              : 'Auto-inject China Hugging Face mirror'}
                          </span>
                        </label>
                      </div>
                    )}

                    {/* --- Kaggle Fields --- */}
                    {selectedProvider === 'kaggle' && (
                      <div className="space-y-3.5" data-testid="acc-fields-kaggle">
                        <div className="rounded-xl border border-warn/30 bg-warn-soft/50 px-3.5 py-2.5 text-xs text-ink leading-relaxed">
                          {locale === 'zh'
                            ? '提示：Kaggle Kernels 属于离线批处理模式，仅用于「快速开始」模板与批处理任务，不支持常驻按需模型端点；脚本均强制设为私有（is_private=true）。'
                            : 'Note: Kaggle Kernels runs private batch jobs only (is_private=true) and does not support persistent Scale-to-Zero endpoints.'}
                        </div>
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                          <label className="block space-y-1.5">
                            <span className="text-sm font-medium text-ink">
                              {locale === 'zh' ? '3. Kaggle 用户名' : '3. Kaggle Username'}
                            </span>
                            <input
                              data-testid="acc-input-kaggle-user"
                              value={kaggleUsername}
                              onChange={(e) => setKaggleUsername(e.target.value)}
                              placeholder="your_kaggle_username"
                              className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none"
                            />
                          </label>
                          <label className="block space-y-1.5">
                            <div className="flex items-center justify-between">
                              <span className="text-sm font-medium text-ink">
                                {locale === 'zh' ? '4. Kaggle API Key' : '4. Kaggle API Key'}
                              </span>
                              <button
                                type="button"
                                onClick={() => setShowSecret((v) => !v)}
                                className="text-xs text-brand hover:underline cursor-pointer"
                              >
                                {showSecret
                                  ? locale === 'zh'
                                    ? '隐藏'
                                    : 'Hide'
                                  : locale === 'zh'
                                    ? '显示'
                                    : 'Show'}
                              </button>
                            </div>
                            <input
                              type={showSecret ? 'text' : 'password'}
                              data-testid="acc-input-kaggle-key"
                              value={kaggleApiKey}
                              onChange={(e) => setKaggleApiKey(e.target.value)}
                              placeholder={
                                locale === 'zh'
                                  ? 'kaggle.json 中的 key'
                                  : 'API key from kaggle.json'
                              }
                              className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none"
                            />
                          </label>
                        </div>
                        <label className="inline-flex items-center gap-2 text-[13px] text-secondary cursor-pointer">
                          <input
                            type="checkbox"
                            checked={kaggleInternet}
                            onChange={(e) => setKaggleInternet(e.target.checked)}
                            className="h-4 w-4 accent-brand rounded"
                          />
                          <span>
                            {locale === 'zh'
                              ? '允许 Kernel 联网拉取 Hugging Face 权重与 pip 依赖（enable_internet）'
                              : 'Enable internet access inside Kaggle Kernel (enable_internet)'}
                          </span>
                        </label>
                      </div>
                    )}

                    {/* --- Modal Fields --- */}
                    {selectedProvider === 'modal' && (
                      <div className="space-y-3.5" data-testid="acc-fields-modal">
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                          <label className="block space-y-1.5">
                            <span className="text-sm font-medium text-ink">
                              {locale === 'zh' ? '3. Modal Token ID' : '3. Modal Token ID'}
                            </span>
                            <input
                              data-testid="acc-input-modal-id"
                              value={modalTokenId}
                              onChange={(e) => setModalTokenId(e.target.value)}
                              placeholder="ak-..."
                              className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none"
                            />
                          </label>
                          <label className="block space-y-1.5">
                            <div className="flex items-center justify-between">
                              <span className="text-sm font-medium text-ink">
                                {locale === 'zh' ? '4. Modal Token Secret' : '4. Modal Token Secret'}
                              </span>
                              <button
                                type="button"
                                onClick={() => setShowSecret((v) => !v)}
                                className="text-xs text-brand hover:underline cursor-pointer"
                              >
                                {showSecret
                                  ? locale === 'zh'
                                    ? '隐藏'
                                    : 'Hide'
                                  : locale === 'zh'
                                    ? '显示'
                                    : 'Show'}
                              </button>
                            </div>
                            <input
                              type={showSecret ? 'text' : 'password'}
                              data-testid="acc-input-modal-secret"
                              value={modalTokenSecret}
                              onChange={(e) => setModalTokenSecret(e.target.value)}
                              placeholder="as-..."
                              className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none"
                            />
                          </label>
                        </div>
                        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                          <label className="block space-y-1">
                            <span className="text-[13px] font-medium text-secondary">
                              {locale === 'zh' ? 'App 名称' : 'App Name'}
                            </span>
                            <input
                              value={modalAppName}
                              onChange={(e) => setModalAppName(e.target.value)}
                              className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none"
                            />
                          </label>
                          <label className="block space-y-1">
                            <span className="text-[13px] font-medium text-secondary">
                              {locale === 'zh' ? '空闲休眠(秒)' : 'Idle Timeout (s)'}
                            </span>
                            <input
                              type="number"
                              min={60}
                              max={3600}
                              value={modalIdleSec}
                              onChange={(e) => setModalIdleSec(e.target.value)}
                              className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none"
                            />
                          </label>
                          <label className="block space-y-1">
                            <span className="text-[13px] font-medium text-secondary">
                              {locale === 'zh' ? '硬上限(秒)' : 'Max Timeout (s)'}
                            </span>
                            <input
                              type="number"
                              min={300}
                              max={86400}
                              value={modalMaxSec}
                              onChange={(e) => setModalMaxSec(e.target.value)}
                              className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none"
                            />
                          </label>
                        </div>
                      </div>
                    )}

                    {/* --- RunPod Fields --- */}
                    {selectedProvider === 'runpod' && (
                      <label className="block space-y-1.5">
                        <div className="flex items-center justify-between">
                          <span className="text-sm font-medium text-ink">
                            {locale === 'zh' ? '3. RunPod API Key' : '3. RunPod API Key'}
                          </span>
                          <button
                            type="button"
                            onClick={() => setShowSecret((v) => !v)}
                            className="text-xs text-brand hover:underline cursor-pointer"
                          >
                            {showSecret
                              ? locale === 'zh'
                                ? '隐藏'
                                : 'Hide'
                              : locale === 'zh'
                                ? '显示明文'
                                : 'Show'}
                          </button>
                        </div>
                        <input
                          type={showSecret ? 'text' : 'password'}
                          data-testid="acc-input-runpod-key"
                          value={runpodKey}
                          onChange={(e) => setRunpodKey(e.target.value)}
                          placeholder="rpa_..."
                          className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink focus:border-brand focus:bg-surface focus:outline-none transition-colors"
                        />
                        <p className="text-xs text-muted">
                          {locale === 'zh'
                            ? '后端接收后会自动生成一对独立的 ed25519 SSH 执行密钥，并与 API Key 一起通过 AES-256-GCM 加密写入本机 Vault（创建 Pod 时自动注入公钥，不进 SQLite，也不会再返回浏览器）。'
                            : 'Backend auto-generates a dedicated ed25519 SSH execution keypair, encrypts it alongside your API Key with AES-256-GCM into local Vault, and injects the public key on Pod creation.'}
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
                          Boolean(missingCredentialReason)
                        }
                      >
                        <span>
                          {submitting
                            ? locale === 'zh'
                              ? '正在加密登记…'
                              : 'Registering…'
                            : selectedProvider === 'colab'
                              ? locale === 'zh'
                                ? '登记账号并获取授权命令'
                                : 'Register & Get Auth Command'
                              : locale === 'zh'
                                ? '加密接入并验证'
                                : 'Encrypt & Register'}
                        </span>
                        <ArrowRight className="h-4 w-4" />
                      </Button>
                    </div>
                  </form>
                )}
              </Card>

              {/* Right: Platform-Specific Credential & Billing Guardrail Card */}
              <Card className="lg:col-span-5 p-5 space-y-4 bg-ok-soft/35 border-ok/25">
                <div className="inline-flex items-center gap-1.5 rounded-full border border-ok/30 bg-surface px-3 py-1 text-xs font-medium text-ok">
                  <ShieldCheck className="h-3.5 w-3.5" weight="fill" />
                  <span>
                    {selectedProvider === 'colab'
                      ? locale === 'zh'
                        ? 'Google Colab 接入原理'
                        : 'How Colab Auth Works'
                      : selectedProvider === 'compshare'
                        ? locale === 'zh'
                          ? '如何获取优云智算公私钥'
                          : 'Getting CompShare API Keys'
                        : selectedProvider === 'autodl'
                          ? locale === 'zh'
                            ? '如何配置 AutoDL 开放接口'
                            : 'Setting Up AutoDL OpenAPI'
                          : selectedProvider === 'kaggle'
                            ? locale === 'zh'
                              ? '如何获取 Kaggle API Key'
                              : 'Getting Kaggle API Key'
                            : selectedProvider === 'modal'
                              ? locale === 'zh'
                                ? '如何获取 Modal Token'
                                : 'Getting Modal Tokens'
                              : selectedProvider === 'runpod'
                                ? locale === 'zh'
                                  ? '如何获取 RunPod API Key'
                                  : 'Getting RunPod API Key'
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
                          {locale === 'zh' ? '登记本地账号槽位：' : 'Create local slot: '}
                        </strong>
                        {locale === 'zh'
                          ? '只登记代号与备注，绝不向你索要 Google 密码或浏览器 Cookie。'
                          : 'Creates a named slot locally without asking for Google passwords or cookies.'}
                      </span>
                    </li>
                    <li className="flex items-start gap-2.5">
                      <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-brand-soft font-mono text-xs font-semibold text-brand">
                        2
                      </span>
                      <span>
                        <strong className="text-ink">
                          {locale === 'zh' ? '执行官方 OAuth2 命令：' : 'Official OAuth2 CLI: '}
                        </strong>
                        {locale === 'zh'
                          ? '下一步会生成一条终端命令，运行并完成 Google 官方授权即可。'
                          : 'Step 3 generates a copyable terminal command for official OAuth2.'}
                      </span>
                    </li>
                    <li className="flex items-start gap-2.5">
                      <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-brand-soft font-mono text-xs font-semibold text-brand">
                        3
                      </span>
                      <span>
                        <strong className="text-ink">
                          {locale === 'zh' ? '本地加密隔离保管：' : 'Local Vault isolation: '}
                        </strong>
                        {locale === 'zh'
                          ? 'Token 仅以 AES-256-GCM 密文存于独立 Vault，调用后立即从内存 tmpfs 擦除。'
                          : 'Encrypted with AES-256-GCM in Vault and wiped from tmpfs after each call.'}
                      </span>
                    </li>
                  </ol>
                )}

                {selectedProvider === 'compshare' && (
                  <ol className="space-y-3 text-[13.5px] leading-relaxed text-secondary">
                    <li className="flex items-start gap-2.5">
                      <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-brand-soft font-mono text-xs font-semibold text-brand">
                        1
                      </span>
                      <span>
                        {locale === 'zh'
                          ? '登录优云智算（compshare.cn）控制台 → 个人中心 → API 密钥，复制 Public Key 与 Private Key。'
                          : 'Open compshare.cn console → API Keys and copy your Public Key & Private Key.'}
                      </span>
                    </li>
                    <li className="flex items-start gap-2.5">
                      <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-brand-soft font-mono text-xs font-semibold text-brand">
                        2
                      </span>
                      <span>
                        {locale === 'zh'
                          ? '开卡默认携带 --no-us3 --no-cfs 避免额外月付存储，且可在左侧设定单卡最高小时价。'
                          : 'Instances launch with --no-us3 --no-cfs and optional --max-price protection.'}
                      </span>
                    </li>
                    <li className="flex items-start gap-2.5">
                      <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-brand-soft font-mono text-xs font-semibold text-brand">
                        3
                      </span>
                      <span>
                        {locale === 'zh'
                          ? '宿主机需已安装 compshare-cli；实时单价与可用库存以优云智算控制台为准。'
                          : 'Requires compshare-cli on the host; live pricing follows CompShare console.'}
                      </span>
                    </li>
                  </ol>
                )}

                {selectedProvider === 'autodl' && (
                  <ol className="space-y-3 text-[13.5px] leading-relaxed text-secondary">
                    <li className="flex items-start gap-2.5">
                      <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-brand-soft font-mono text-xs font-semibold text-brand">
                        1
                      </span>
                      <span>
                        {locale === 'zh'
                          ? '登录 AutoDL 控制台 → 账户设置 → 开发者 API Token，申请并复制 Token。'
                          : 'Open AutoDL Console → Account Settings → Developer API Token.'}
                      </span>
                    </li>
                    <li className="flex items-start gap-2.5">
                      <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-brand-soft font-mono text-xs font-semibold text-brand">
                        2
                      </span>
                      <span>
                        {locale === 'zh'
                          ? '在「设置 → SSH 公钥」预先添加你的公钥，再将对应私钥粘贴至左侧；我们绝不使用 root_password。'
                          : 'Add your SSH public key in AutoDL Settings first; root_password is never used.'}
                      </span>
                    </li>
                    <li className="flex items-start gap-2.5">
                      <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-brand-soft font-mono text-xs font-semibold text-brand">
                        3
                      </span>
                      <span>
                        {locale === 'zh'
                          ? '任务结束严格执行两段式「关机 → 确认停机 → 彻底释放」，现金与代金券余额分列显示。'
                          : 'Fail-closed two-phase power_off → release stops disk billing; cash & vouchers stay separate.'}
                      </span>
                    </li>
                  </ol>
                )}

                {selectedProvider === 'kaggle' && (
                  <ol className="space-y-3 text-[13.5px] leading-relaxed text-secondary">
                    <li className="flex items-start gap-2.5">
                      <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-brand-soft font-mono text-xs font-semibold text-brand">
                        1
                      </span>
                      <span>
                        {locale === 'zh'
                          ? '登录 kaggle.com → 右上角头像 → Settings → API → Create New Token 下载 kaggle.json。'
                          : 'Open kaggle.com → Settings → API → Create New Token to download kaggle.json.'}
                      </span>
                    </li>
                    <li className="flex items-start gap-2.5">
                      <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-brand-soft font-mono text-xs font-semibold text-brand">
                        2
                      </span>
                      <span>
                        {locale === 'zh'
                          ? '将文件中的 username 与 key 填入左侧；免费周配额与可用卡型以 Kaggle 官方实时政策为准。'
                          : 'Paste username & key from kaggle.json; free weekly quota follows live Kaggle limits.'}
                      </span>
                    </li>
                    <li className="flex items-start gap-2.5">
                      <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-brand-soft font-mono text-xs font-semibold text-brand">
                        3
                      </span>
                      <span>
                        {locale === 'zh'
                          ? '宿主机需通过 uv tool install --python 3.15.3 kaggle==2.2.5 安装 CLI；输入文件打包上限 8 MB。'
                          : 'Host installs CLI via uv tool install --python 3.15.3 kaggle==2.2.5; 8 MB input bundle cap.'}
                      </span>
                    </li>
                  </ol>
                )}

                {selectedProvider === 'modal' && (
                  <ol className="space-y-3 text-[13.5px] leading-relaxed text-secondary">
                    <li className="flex items-start gap-2.5">
                      <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-brand-soft font-mono text-xs font-semibold text-brand">
                        1
                      </span>
                      <span>
                        {locale === 'zh'
                          ? '登录 modal.com → Settings → API Tokens → New Token，复制 ak-... 与 as-...。'
                          : 'Open modal.com → Settings → API Tokens → New Token and copy ak-... & as-...'}
                      </span>
                    </li>
                    <li className="flex items-start gap-2.5">
                      <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-brand-soft font-mono text-xs font-semibold text-brand">
                        2
                      </span>
                      <span>
                        {locale === 'zh'
                          ? '取消任务或休眠端点时会显式调用 terminate(wait=True) 立即终止远端沙箱，按秒计费以 Modal 账单为准。'
                          : 'Cancel/sleep calls terminate(wait=True) immediately; live per-second billing follows Modal.'}
                      </span>
                    </li>
                    <li className="flex items-start gap-2.5">
                      <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-brand-soft font-mono text-xs font-semibold text-brand">
                        3
                      </span>
                      <span>
                        {locale === 'zh'
                          ? '宿主机需在隔离 Python 环境安装 modal>=1.7.0（可通过 GPU_BOATS_MODAL_PYTHON_BIN 指定）。'
                          : 'Host requires modal>=1.7.0 in an isolated Python env (GPU_BOATS_MODAL_PYTHON_BIN).'}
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
                          ? '点击 + API Key，选择 Read & Write 权限，复制 rpa_... 密钥粘贴到左侧。'
                          : 'Click + API Key (Read & Write), then copy rpa_... into the left field.'}
                      </span>
                    </li>
                    <li className="flex items-start gap-2.5">
                      <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-brand-soft font-mono text-xs font-semibold text-brand">
                        3
                      </span>
                      <span>
                        {locale === 'zh'
                          ? '任务结束后会自动销毁临时 Pod，避免忘记关机持续扣费（按 USD 结算）。'
                          : 'Ephemeral pods terminate automatically once each job finishes (billed in USD).'}
                      </span>
                    </li>
                  </ol>
                )}

                {selectedProvider === 'ssh' && (
                  <div className="space-y-2.5 text-[13.5px] leading-relaxed text-secondary">
                    <p>
                      {locale === 'zh'
                        ? '为避免服务器 SSH 私钥经过浏览器内存，GPU.Boats 故意不提供网页上传私钥表单。'
                        : 'To keep SSH private keys out of the browser, GPU.Boats imports SSH nodes directly on the host CLI.'}
                    </p>
                    <p>
                      {locale === 'zh'
                        ? '左侧已按你的主机信息拼好本地生成脚本（自动读取本机私钥 PEM 并通过 ssh-keyscan 采集严格主机指纹）与导入命令，加密写入 Vault 后会自动删除临时 ssh.json。'
                        : 'Use the host-side script on the left to build a 0600 ssh.json (with private_key_pem + ssh-keyscan known_hosts), import it into Vault, and delete the temp file.'}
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
                        ? '可放心测试端点、Embedding / Chat 与模板任务，完全不会产生任何云端费用。'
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
                          ? `平台记录 ${liveCreatedAccount.id} 已登记 · 还差最后一步 OAuth 授权`
                          : `Platform ${liveCreatedAccount.id} registered · Complete OAuth next`
                        : locale === 'zh'
                          ? `算力平台 ${liveCreatedAccount.id} 已加密接入并就绪`
                          : `Platform ${liveCreatedAccount.id} is ready`}
                    </h2>
                    <p className="mt-0.5 text-sm text-secondary">
                      {liveCreatedAccount.label} · {liveCreatedAccount.provider} ·{' '}
                      <span className="font-mono font-semibold text-ink">
                        {formatAccountBalance(liveCreatedAccount, providers, locale, 2)}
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
                      ? '在运行 GPU.Boats 的终端粘贴执行此命令，完成 Google 官方 OAuth2 授权：'
                      : 'Run this command in your GPU.Boats host terminal to complete Google OAuth2:'}
                  </div>
                  <div className="flex items-center gap-2">
                    <code className="flex-1 truncate rounded-xl border border-hairline bg-surface px-3.5 py-2.5 font-mono text-sm text-ink">
                      {`gpu-boats accounts auth ${liveCreatedAccount.id}`}
                    </code>
                    <Button
                      variant="primary"
                      onClick={() =>
                        copyText(
                          `gpu-boats accounts auth ${liveCreatedAccount.id}`,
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
                </div>
              )}

              <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                <div className="flex flex-wrap items-center gap-2">
                  <Button
                    variant="primary"
                    data-testid="acc-step3-sync-btn"
                    disabled={syncingIds.has(liveCreatedAccount.id)}
                    onClick={() => void handleSyncUsage(liveCreatedAccount)}
                  >
                    <ArrowsClockwise
                      className={`h-4 w-4 ${syncingIds.has(liveCreatedAccount.id) ? 'animate-spin' : ''}`}
                    />
                    {liveCreatedAccount.provider === 'colab'
                      ? locale === 'zh'
                        ? '我已完成授权，立即同步余额验证'
                        : 'Verify Auth & Sync Balance'
                      : locale === 'zh'
                        ? '立即验证连通性与状态'
                        : 'Verify Connectivity & Status'}
                  </Button>

                  {liveCreatedSupportsEndpoints ? (
                    <Button variant="secondary" onClick={() => onNavigate('endpoints')}>
                      {locale === 'zh' ? '去创建按需模型端点 →' : 'Create Model Endpoint →'}
                    </Button>
                  ) : (
                    <Button variant="secondary" onClick={() => onNavigate('quickstart')}>
                      {locale === 'zh' ? '去快速开始跑批处理任务 →' : 'Run Batch Task →'}
                    </Button>
                  )}

                  {liveCreatedSupportsEndpoints && (
                    <Button variant="ghost" onClick={() => onNavigate('quickstart')}>
                      {locale === 'zh' ? '去快速开始' : 'Go to Quick Start'}
                    </Button>
                  )}
                </div>

                <Button
                  variant="ghost"
                  onClick={() => {
                    setUserToggledTab(true);
                    setActiveTab('list');
                  }}
                >
                  {locale === 'zh' ? '查看已接入平台' : 'View Connected Platforms'}
                </Button>
              </div>
            </Card>
          )}
        </div>
      )}
    </div>
  );
};

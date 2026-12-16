export interface ComputePlatformSpec {
  id: string;
  nameEn: string;
  nameZh: string;
  regionEn: string;
  regionZh: string;
  gpus: string;
  billing: string;
  endpoints: boolean;
  authEn: string;
  authZh: string;
  summaryEn: string;
  summaryZh: string;
}

export const COMPUTE_PLATFORMS: ComputePlatformSpec[] = [
  {
    id: 'colab',
    nameEn: 'Google Colab',
    nameZh: 'Google Colab',
    regionEn: 'Global',
    regionZh: '海外 / 订阅额度',
    gpus: 'T4 · L4 · G4 · A100 · H100',
    billing: 'CU',
    endpoints: true,
    authEn: 'Isolated OAuth2 Vault',
    authZh: '隔离 OAuth2 Vault',
    summaryEn: 'Put idle Google AI Pro / Ultra Compute Units to work with automatic stop-and-verify release.',
    summaryZh: '盘活 Google AI Pro / Ultra 闲置 CU，任务完成或闲置后自动释放并核验归零。',
  },
  {
    id: 'compshare',
    nameEn: 'CompShare (UCloud)',
    nameZh: '优云智算 CompShare',
    regionEn: 'China Mainland',
    regionZh: '国内直连',
    gpus: 'RTX 4090 · 5090 · A100 · H200',
    billing: 'CNY',
    endpoints: true,
    authEn: 'API Keypair + CLI',
    authZh: 'API 密钥对 + CLI',
    summaryEn: 'Direct China mainland connectivity with automatic ModelScope mirror acceleration and max-price guards.',
    summaryZh: '国内低延迟直连，默认启用魔搭 ModelScope 镜像加速，支持最高小时单价保护。',
  },
  {
    id: 'autodl',
    nameEn: 'AutoDL',
    nameZh: 'AutoDL',
    regionEn: 'China Mainland',
    regionZh: '国内直连',
    gpus: 'RTX 3090 · 4090 · A100 · H800',
    billing: 'CNY',
    endpoints: true,
    authEn: 'OpenAPI Token + SSH PEM',
    authZh: 'API Token + OpenSSH 私钥',
    summaryEn: 'Strict SSH key-only access with two-phase power-off and confirmed release to prevent surprise billing.',
    summaryZh: '严格禁用密码登录，关机核验后再释放实例，彻底杜绝异常计费。',
  },
  {
    id: 'modal',
    nameEn: 'Modal Sandboxes',
    nameZh: 'Modal Sandboxes',
    regionEn: 'Global Serverless',
    regionZh: '海外 Serverless',
    gpus: 'T4 · L4 · A10G · L40S · A100 · H100',
    billing: 'USD',
    endpoints: true,
    authEn: 'Token ID + Secret',
    authZh: 'Token ID + Secret',
    summaryEn: 'Sub-second sandbox cold starts with per-second billing and strict idle termination timeouts.',
    summaryZh: '秒级沙箱拉起与按秒计费，内建空闲自动销毁超时，适合弹性按需 API 端点。',
  },
  {
    id: 'runpod',
    nameEn: 'RunPod',
    nameZh: 'RunPod',
    regionEn: 'Global Cloud',
    regionZh: '海外高性价比',
    gpus: 'RTX 4090 · L4 · A100 · H100',
    billing: 'USD',
    endpoints: true,
    authEn: 'GraphQL Key + Ephemeral SSH',
    authZh: 'API Key + 自动密钥对',
    summaryEn: 'On-demand Community & Secure cloud pods with ephemeral keypair verification and stdin-only secrets.',
    summaryZh: '支持 Community / Secure 按需 Pod，密钥经 stdin 管道传入绝不暴露命令行参数。',
  },
  {
    id: 'kaggle',
    nameEn: 'Kaggle Kernels',
    nameZh: 'Kaggle Kernels',
    regionEn: 'Free Weekly Quota',
    regionZh: '免费每周 30h 额度',
    gpus: 'T4x2 · P100 · TPU v3-8',
    billing: 'Free Quota',
    endpoints: false,
    authEn: 'Username + API Key',
    authZh: '用户名 + API Key',
    summaryEn: 'Private-only batch kernel execution (is_private=True hardcoded) ideal for zero-cost offline batch jobs.',
    summaryZh: '强制私有内核执行（硬编码 is_private=True），零成本跑通批量向量化与离线评测。',
  },
  {
    id: 'ssh',
    nameEn: 'Self-Hosted SSH GPU',
    nameZh: '自有 SSH GPU 主机',
    regionEn: 'Local / Homelab / VPC',
    regionZh: '本机 / 实验室 / 内网',
    gpus: 'Any CUDA / Local GPU',
    billing: 'Local / Zero',
    endpoints: true,
    authEn: 'Ed25519 Key + Pinned known_hosts',
    authZh: 'Ed25519 私钥 + known_hosts 钉扎',
    summaryEn: 'Bring your own workstation or bare-metal server under the same RBAC, audit logs, and OpenAI endpoints.',
    summaryZh: '把实验室或闲置 GPU 工作站纳入统一控制平面、RBAC 权限与按需模型端点管理。',
  },
];

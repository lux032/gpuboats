import type { AccountRecord, ProviderInfo } from './api';
import type { Locale } from './i18n';

export type BillingUnit = 'CU' | 'CNY' | 'USD' | 'FREE_QUOTA' | 'SELF_HOSTED';

const DEFAULT_PROVIDER_UNIT: Record<string, BillingUnit> = {
  colab: 'CU',
  mock: 'CU',
  autodl: 'CNY',
  compshare: 'CNY',
  runpod: 'USD',
  modal: 'USD',
  kaggle: 'FREE_QUOTA',
  ssh: 'SELF_HOSTED',
};

export const GPU_CU_RATES: Record<string, number> = {
  CPU: 0.1,
  T4: 1.96,
  L4: 4.82,
  G4: 10.5,
  A100: 11.77,
  H100: 22.0,
};

export function getEstimatedDailyCu(gpu: string): number | null {
  const rate = GPU_CU_RATES[gpu.toUpperCase()];
  if (rate === undefined) return null;
  return Number((rate * 24).toFixed(1));
}

export function formatEstDailyCu(gpu: string, locale: Locale): string {
  const daily = getEstimatedDailyCu(gpu);
  if (daily === null) {
    return locale === 'zh' ? '按平台实时费率计费' : 'Rate varies by platform';
  }
  return locale === 'zh' ? `约 ${daily.toFixed(1)} CU / 24h` : `~${daily.toFixed(1)} CU / 24h`;
}

export function formatHoursForCu(cu: number, gpu: string, locale: Locale): string {
  const rate = GPU_CU_RATES[gpu.toUpperCase()];
  if (rate === undefined || rate <= 0) {
    return locale === 'zh' ? '在线时长按平台实际费率核算' : 'Runtime varies by platform rate';
  }
  const hrs = cu / rate;
  if (hrs >= 24) {
    return locale === 'zh' ? '可覆盖全天 24 小时' : 'Covers full 24h/day';
  }
  return locale === 'zh' ? `约可连续在线 ${hrs.toFixed(1)} 小时` : `~${hrs.toFixed(1)}h continuous`;
}

export function resolveBillingUnit(
  account: Pick<AccountRecord, 'provider' | 'billing_unit'>,
  providers: ProviderInfo[]
): BillingUnit {
  const fromAcc = account.billing_unit;
  if (
    fromAcc === 'CU' ||
    fromAcc === 'CNY' ||
    fromAcc === 'USD' ||
    fromAcc === 'FREE_QUOTA' ||
    fromAcc === 'SELF_HOSTED'
  ) {
    return fromAcc;
  }
  const fromProv = providers.find((p) => p.name === account.provider)?.billing_unit;
  if (
    fromProv === 'CU' ||
    fromProv === 'CNY' ||
    fromProv === 'USD' ||
    fromProv === 'FREE_QUOTA' ||
    fromProv === 'SELF_HOSTED'
  ) {
    return fromProv;
  }
  return DEFAULT_PROVIDER_UNIT[account.provider] ?? 'CU';
}

export function providerSupportsEndpoints(
  providerName: string,
  providers: ProviderInfo[]
): boolean {
  const live = providers.find((p) => p.name === providerName);
  if (live && typeof live.supports_endpoints === 'boolean') {
    return (
      live.supports_endpoints &&
      (live.supports_persistent_background_process ?? true)
    );
  }
  return providerName !== 'kaggle';
}

export function formatAmountForUnit(
  amount: number,
  unit: BillingUnit,
  digits = 2
): string {
  if (unit === 'CNY') return `¥${amount.toFixed(digits)}`;
  if (unit === 'USD') return `$${amount.toFixed(digits)}`;
  return `${amount.toFixed(digits)} CU`;
}

export function formatAccountBalance(
  account: AccountRecord,
  providers: ProviderInfo[],
  locale: Locale,
  digits = 2
): string {
  const unit = resolveBillingUnit(account, providers);
  if (unit === 'FREE_QUOTA') {
    return locale === 'zh' ? '免费周配额' : 'Free Quota';
  }
  if (unit === 'SELF_HOSTED') {
    return locale === 'zh' ? '自有算力' : 'Self-Hosted';
  }
  if (account.cu_balance === null) {
    const prov = providers.find((p) => p.name === account.provider);
    if (prov && prov.supports_usage_query === false) {
      return locale === 'zh' ? '按量直扣（见官方账单）' : 'Metered on platform';
    }
    return locale === 'zh' ? '尚未同步' : 'Not synced';
  }
  const base = formatAmountForUnit(account.cu_balance, unit, digits);
  if (unit === 'CNY' && account.voucher_balance && account.voucher_balance > 0) {
    return locale === 'zh'
      ? `${base}（另含券 ¥${account.voucher_balance.toFixed(digits)}）`
      : `${base} (+¥${account.voucher_balance.toFixed(digits)} voucher)`;
  }
  return base;
}

export interface GroupedBalanceSummary {
  segments: Array<{ unit: BillingUnit; text: string }>;
  summaryText: string | null;
}

/**
 * Group balances strictly by billing_unit (CU / CNY / USD).
 * Never sums heterogeneous currencies together.
 */
export function summarizeBalancesByUnit(
  accounts: AccountRecord[],
  providers: ProviderInfo[],
  locale: Locale,
  digits = 1
): GroupedBalanceSummary {
  const sums: Partial<Record<'CU' | 'CNY' | 'USD', number>> = {};
  let cnyVoucher = 0;

  for (const acc of accounts) {
    const unit = resolveBillingUnit(acc, providers);
    if (unit !== 'CU' && unit !== 'CNY' && unit !== 'USD') continue;
    if (acc.cu_balance === null) continue;
    sums[unit] = (sums[unit] ?? 0) + acc.cu_balance;
    if (unit === 'CNY' && acc.voucher_balance && acc.voucher_balance > 0) {
      cnyVoucher += acc.voucher_balance;
    }
  }

  const segments: Array<{ unit: BillingUnit; text: string }> = [];
  if (sums.CU !== undefined) {
    segments.push({ unit: 'CU', text: `${sums.CU.toFixed(digits)} CU` });
  }
  if (sums.CNY !== undefined) {
    const voucherText =
      cnyVoucher > 0
        ? locale === 'zh'
          ? `（券 ¥${cnyVoucher.toFixed(digits)}）`
          : ` (+¥${cnyVoucher.toFixed(digits)} vch)`
        : '';
    segments.push({ unit: 'CNY', text: `¥${sums.CNY.toFixed(digits)}${voucherText}` });
  }
  if (sums.USD !== undefined) {
    segments.push({ unit: 'USD', text: `$${sums.USD.toFixed(digits)}` });
  }

  return {
    segments,
    summaryText: segments.length > 0 ? segments.map((s) => s.text).join(' · ') : null,
  };
}

const HF_MODEL_ID_RE = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}\/[a-zA-Z0-9._-]{1,128}$/;

/**
 * Clean pasted Hugging Face URLs (e.g. https://huggingface.co/org/repo/tree/main)
 * or whitespace into canonical `org/repo` form.
 */
export function sanitizeHfModelInput(raw: string): string {
  const trimmed = raw.trim();
  if (!trimmed) return '';
  const urlMatch = trimmed.match(
    /^(?:https?:\/\/)?(?:www\.)?(?:huggingface\.co|hf\.co|hf-mirror\.com)\/([^?\s#]+)/i
  );
  if (urlMatch && urlMatch[1]) {
    const segs = urlMatch[1].split('/').filter(Boolean);
    if (segs.length >= 2 && segs[0] !== 'datasets' && segs[0] !== 'spaces') {
      return `${segs[0]}/${segs[1]}`;
    }
  }
  return trimmed.replace(/^\/+|\/+$/g, '');
}

export function isValidHfModelId(value: string): boolean {
  const cleaned = value.trim();
  if (!cleaned || cleaned.includes('..')) return false;
  return HF_MODEL_ID_RE.test(cleaned);
}

export interface LadderRateRange {
  minRate: number;
  maxRate: number;
  minGpu: string;
  maxGpu: string;
  primaryRate: number;
  primaryGpu: string;
  complete: boolean;
}

export function getLadderRateRange(
  accelerators: string[],
  rateOverrides?: Record<string, number | null | undefined>
): LadderRateRange | null {
  const valid: Array<{ gpu: string; rate: number }> = [];
  let missingAny = false;
  for (const raw of accelerators) {
    const gpu = raw.trim().toUpperCase();
    if (!gpu) continue;
    const override = rateOverrides?.[gpu];
    const rate =
      typeof override === 'number' && Number.isFinite(override) && override > 0
        ? override
        : GPU_CU_RATES[gpu];
    if (rate !== undefined && rate > 0) {
      valid.push({ gpu, rate });
    } else {
      missingAny = true;
    }
  }
  if (valid.length === 0) return null;
  let minItem = valid[0];
  let maxItem = valid[0];
  for (const item of valid) {
    if (item.rate < minItem.rate) minItem = item;
    if (item.rate > maxItem.rate) maxItem = item;
  }
  return {
    minRate: minItem.rate,
    maxRate: maxItem.rate,
    minGpu: minItem.gpu,
    maxGpu: maxItem.gpu,
    primaryRate: valid[0].rate,
    primaryGpu: valid[0].gpu,
    complete: !missingAny,
  };
}

function roundNiceCu(raw: number): number {
  const clamped = Math.min(1000, Math.max(1, raw));
  if (clamped <= 10) return Math.ceil(clamped);
  if (clamped <= 50) return Math.ceil(clamped / 5) * 5;
  return Math.min(1000, Math.ceil(clamped / 10) * 10);
}

export interface DynamicCuChip {
  value: number;
  label: string;
  hint: string;
}

export function buildDynamicDailyCuPresets(
  accelerators: string[],
  locale: Locale,
  rateOverrides?: Record<string, number | null | undefined>
): DynamicCuChip[] {
  const range = getLadderRateRange(accelerators, rateOverrides);
  if (!range || !range.complete) {
    return [];
  }
  const baseRate = range.primaryRate;
  const baseGpu = range.primaryGpu;
  const specs = [
    { hrs: 2, zh: '~2h 轻用', en: '~2h light' },
    { hrs: 6, zh: '~6h 日间', en: '~6h day' },
    { hrs: 12, zh: '~12h 半天', en: '~12h half' },
    { hrs: 24, zh: '24h 全天', en: '24h full' },
  ];
  const seen = new Set<number>();
  const out: DynamicCuChip[] = [];
  for (const sp of specs) {
    const val = roundNiceCu(baseRate * sp.hrs);
    if (seen.has(val)) continue;
    seen.add(val);
    out.push({
      value: val,
      label: `${val} CU`,
      hint: locale === 'zh' ? `${baseGpu} ${sp.zh}` : `${baseGpu} ${sp.en}`,
    });
  }
  return out;
}

export function formatLadderCoverageForCu(
  cu: number,
  accelerators: string[],
  locale: Locale,
  rateOverrides?: Record<string, number | null | undefined>
): string {
  const range = getLadderRateRange(accelerators, rateOverrides);
  if (!range || !range.complete || !Number.isFinite(cu) || cu <= 0) {
    return locale === 'zh' ? '在线时长按平台实时费率核算' : 'Runtime varies by platform rate';
  }
  if (range.minGpu === range.maxGpu || Math.abs(range.minRate - range.maxRate) < 0.01) {
    const hrs = cu / range.primaryRate;
    if (hrs >= 24) {
      return locale === 'zh' ? '可覆盖全天 24 小时' : 'Covers full 24h/day';
    }
    return locale === 'zh' ? `约可连续在线 ${hrs.toFixed(1)} 小时` : `~${hrs.toFixed(1)}h continuous`;
  }
  const minHrs = cu / range.maxRate;
  const maxHrs = cu / range.minRate;
  const fmt = (h: number) => (h >= 24 ? '24h+' : `${h.toFixed(1)}h`);
  return locale === 'zh'
    ? `${range.maxGpu} 约 ${fmt(minHrs)} ～ ${range.minGpu} 约 ${fmt(maxHrs)}`
    : `~${fmt(minHrs)} on ${range.maxGpu} – ~${fmt(maxHrs)} on ${range.minGpu}`;
}

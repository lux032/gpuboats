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

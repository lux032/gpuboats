import { Check, Copy, Plugs, WarningCircle, X } from '@phosphor-icons/react';
import React, { useState } from 'react';
import type { AccountRecord, JobRecord, ProviderInfo, RuntimeRecord } from '../../lib/api';
import { summarizeBalancesByUnit } from '../../lib/billing';
import { copy, type Locale } from '../../lib/i18n';

export type Tone = 'neutral' | 'brand' | 'ok' | 'warn' | 'danger';

export function statusToTone(status: string): Tone {
  switch (status) {
    case 'succeeded':
    case 'active':
    case 'released':
      return 'ok';
    case 'running':
    case 'hunting':
    case 'warming':
    case 'provisioning':
    case 'uploading':
    case 'downloading':
    case 'queued':
    case 'creating':
    case 'stopping':
    case 'cancel_requested':
    case 'pending':
    case 'cleanup_pending':
      return 'warn';
    case 'failed':
    case 'frozen':
    case 'cleanup_unknown':
    case 'orphan':
    case 'interrupted':
    case 'auth_expired':
    case 'unknown':
      return 'danger';
    case 'cancelled':
    case 'stopped':
    case 'disabled':
    case 'none':
    default:
      return 'neutral';
  }
}

const BADGE_TONE_CLASSES: Record<Tone, string> = {
  neutral: 'bg-subtle text-secondary border-hairline',
  brand: 'bg-brand-soft text-brand border-brand-border',
  ok: 'bg-ok-soft text-ok border-ok/25',
  warn: 'bg-warn-soft text-warn border-warn/25',
  danger: 'bg-danger-soft text-danger border-danger/25',
};

export const Badge: React.FC<{
  tone?: Tone;
  mono?: boolean;
  className?: string;
  children: React.ReactNode;
}> = ({ tone = 'neutral', mono = true, className = '', children }) => (
  <span
    className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-xs font-medium leading-none whitespace-nowrap ${
      mono ? 'font-mono' : ''
    } ${BADGE_TONE_CLASSES[tone]} ${className}`}
  >
    {children}
  </span>
);

export const Button: React.FC<
  React.ButtonHTMLAttributes<HTMLButtonElement> & {
    variant?: 'primary' | 'secondary' | 'ghost' | 'danger';
    size?: 'sm' | 'md';
  }
> = ({ variant = 'secondary', size = 'md', className = '', type = 'button', ...rest }) => {
  const variantCls =
    variant === 'primary'
      ? 'bg-brand text-white border border-transparent shadow-cta hover:bg-brand-hover'
      : variant === 'danger'
        ? 'bg-danger text-white border border-transparent hover:opacity-92'
        : variant === 'ghost'
          ? 'bg-transparent text-muted border border-transparent hover:bg-subtle hover:text-ink'
          : 'bg-surface text-ink border border-hairline hover:bg-subtle/75 hover:border-border-strong';

  const sizeCls =
    size === 'sm'
      ? 'min-h-8 px-3 py-1.5 text-[13px] gap-1.5'
      : 'min-h-10 px-4 py-2 text-sm gap-2';

  return (
    <button
      type={type}
      className={`inline-flex shrink-0 items-center justify-center rounded-xl font-medium transition-all duration-150 ease-out active:scale-[0.985] disabled:opacity-45 disabled:pointer-events-none cursor-pointer ${variantCls} ${sizeCls} ${className}`}
      {...rest}
    />
  );
};

export const Card: React.FC<
  React.HTMLAttributes<HTMLDivElement> & {
    className?: string;
    children: React.ReactNode;
  }
> = ({ className = '', children, ...rest }) => (
  <div
    className={`rounded-2xl border border-hairline bg-surface shadow-stage ${className}`}
    {...rest}
  >
    {children}
  </div>
);

export const EmptyState: React.FC<{
  icon?: React.ReactNode;
  title: string;
  description: string;
  action?: React.ReactNode;
  compact?: boolean;
}> = ({ icon, title, description, action, compact = false }) => (
  <div
    className={`flex flex-col items-center justify-center text-center ${
      compact ? 'px-5 py-9' : 'px-6 py-16'
    }`}
  >
    <div className="mb-3.5 flex h-10 w-10 items-center justify-center rounded-xl border border-hairline bg-subtle text-muted">
      {icon ?? <Plugs className="h-4 w-4" />}
    </div>
    <h3 className="text-base font-semibold tracking-tight text-ink">{title}</h3>
    <p className="mt-1.5 max-w-md text-sm text-muted leading-relaxed">{description}</p>
    {action && <div className="mt-4">{action}</div>}
  </div>
);

export const ErrorNotice: React.FC<{
  title: string;
  message: string;
  copyableText?: string;
  onDismiss?: () => void;
  action?: React.ReactNode;
  locale?: Locale;
}> = ({ title, message, copyableText, onDismiss, action, locale }) => {
  const [copied, setCopied] = useState(false);
  const resolvedLocale: Locale =
    locale ??
    (typeof document !== 'undefined' && document.documentElement.lang.startsWith('en')
      ? 'en'
      : 'zh');
  return (
    <div
      role="alert"
      className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-danger/25 bg-danger-soft px-4 py-3 text-sm animate-panel"
    >
      <div className="flex items-start gap-2.5 min-w-0 flex-1">
        <WarningCircle className="mt-0.5 h-4 w-4 shrink-0 text-danger" weight="fill" />
        <div className="min-w-0">
          <div className="font-semibold text-danger">{title}</div>
          <div className="mt-0.5 text-secondary break-words">{message}</div>
        </div>
      </div>
      <div className="flex items-center gap-1.5 shrink-0">
        {copyableText && (
          <Button
            variant="ghost"
            size="sm"
            onClick={() => {
              void navigator.clipboard?.writeText(copyableText);
              setCopied(true);
              window.setTimeout(() => setCopied(false), 1800);
            }}
          >
            {copied ? <Check className="h-3.5 w-3.5 text-ok" /> : <Copy className="h-3.5 w-3.5" />}
            {resolvedLocale === 'zh'
              ? copied
                ? '已复制'
                : '复制'
              : copied
                ? 'Copied'
                : 'Copy'}
          </Button>
        )}
        {action}
        {onDismiss && (
          <button
            type="button"
            onClick={onDismiss}
            aria-label="Dismiss error"
            className="rounded-lg p-1 text-danger/70 hover:text-danger transition-colors cursor-pointer"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        )}
      </div>
    </div>
  );
};

export interface StepItem {
  id: number;
  label: string;
  description?: string;
  completed?: boolean;
  disabled?: boolean;
}

export const Stepper: React.FC<{
  steps: StepItem[];
  current: number;
  onSelect?: (stepId: number) => void;
}> = ({ steps, current, onSelect }) => (
  <nav aria-label="Progress" className="py-0.5">
    <ol className="flex flex-nowrap items-center justify-center">
      {steps.map((s, idx) => {
        const isCurrent = s.id === current;
        const isDone = s.completed !== undefined ? s.completed && !isCurrent : s.id < current;
        const isLast = idx === steps.length - 1;
        return (
          <li key={s.id} className="flex items-center shrink-0">
            <button
              type="button"
              disabled={s.disabled}
              aria-current={isCurrent ? 'step' : undefined}
              onClick={() => onSelect?.(s.id)}
              className="group inline-flex items-center gap-1.5 sm:gap-2 rounded-full px-1.5 sm:px-2.5 py-1 text-left transition-all duration-150 cursor-pointer disabled:cursor-not-allowed disabled:opacity-45"
            >
              <span
                className={`flex h-5 w-5 sm:h-6 sm:w-6 shrink-0 items-center justify-center rounded-full text-xs font-mono font-semibold transition-all duration-300 ${
                  isCurrent
                    ? 'bg-brand text-white ring-4 ring-brand/14 scale-[1.03]'
                    : isDone
                      ? 'bg-ok text-white'
                      : 'border border-hairline bg-surface text-muted group-hover:border-border-strong group-hover:text-ink'
                }`}
              >
                {isDone ? <Check className="h-3.5 w-3.5" weight="bold" /> : s.id}
              </span>
              <span
                className={`text-xs sm:text-sm tracking-[-0.01em] whitespace-nowrap transition-colors ${
                  isCurrent
                    ? 'font-semibold text-ink'
                    : isDone
                      ? 'font-medium text-secondary'
                      : 'font-normal text-muted group-hover:text-ink'
                }`}
              >
                {s.label}
              </span>
            </button>
            {!isLast && (
              <div className="relative mx-1 sm:mx-4 h-[1.5px] w-4 sm:w-14 overflow-hidden rounded-full bg-hairline shrink-0">
                <div
                  className="absolute inset-y-0 left-0 rounded-full bg-ok/65 transition-all duration-500 ease-[cubic-bezier(0.22,1,0.36,1)]"
                  style={{ width: isDone ? '100%' : '0%' }}
                />
              </div>
            )}
          </li>
        );
      })}
    </ol>
  </nav>
);

export const ResourceStrip: React.FC<{
  locale: Locale;
  connected: boolean;
  isLoading: boolean;
  isError: boolean;
  accounts: AccountRecord[];
  runtimes: RuntimeRecord[];
  jobs: JobRecord[];
  providers: ProviderInfo[];
}> = ({ locale, connected, isLoading, isError, accounts, runtimes, jobs, providers }) => {
  const t = copy[locale];

  const groupedBalances = summarizeBalancesByUnit(accounts, providers, locale, 1);

  const activeRuntimes = runtimes.filter(
    (r) => r.state === 'active' || r.state === 'creating'
  ).length;
  const activeJobs = jobs.filter((j) =>
    ['queued', 'provisioning', 'uploading', 'running', 'downloading'].includes(j.status)
  ).length;
  const queuedJobs = jobs.filter((j) => j.status === 'queued').length;
  const frozenCount = accounts.filter((a) => a.status === 'frozen').length;

  const unavailableLabel = !connected ? t.metrics.notConnected : t.metrics.unavailable;

  const renderMetricValue = (content: React.ReactNode) => {
    if (!connected || isError) {
      return <span className="text-sm font-medium text-muted">{unavailableLabel}</span>;
    }
    if (isLoading) {
      return <span className="inline-block h-5 w-16 rounded-md bg-subtle animate-pulse" />;
    }
    return content;
  };

  return (
    <section
      aria-label={locale === 'zh' ? '核心资源概览' : 'Core Resource Overview'}
      className="grid grid-cols-2 lg:grid-cols-4 gap-3.5"
    >
      <div className="rounded-2xl border border-hairline bg-surface px-5 py-4 shadow-stage transition-colors hover:border-border-strong">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[13px] font-medium text-muted">{t.metrics.balance}</span>
          {connected && !isError && frozenCount > 0 && (
            <Badge tone="danger">{frozenCount} Frozen</Badge>
          )}
        </div>
        <div className="mt-2 font-mono text-lg font-semibold tracking-tight text-ink tabular">
          {renderMetricValue(
            groupedBalances.summaryText ? (
              <span className="break-words">{groupedBalances.summaryText}</span>
            ) : (
              <span className="text-sm font-medium text-muted">{t.metrics.unavailable}</span>
            )
          )}
        </div>
      </div>

      <div className="rounded-2xl border border-hairline bg-surface px-5 py-4 shadow-stage transition-colors hover:border-border-strong">
        <div className="text-[13px] font-medium text-muted">{t.metrics.activeRuntimes}</div>
        <div className="mt-2 font-mono text-2xl font-semibold tracking-tight text-ink tabular">
          {renderMetricValue(
            <>
              {activeRuntimes}
              <span className="ml-1.5 text-[13px] font-normal text-muted">
                / {runtimes.length} {locale === 'zh' ? '条记录' : 'total'}
              </span>
            </>
          )}
        </div>
      </div>

      <div className="rounded-2xl border border-hairline bg-surface px-5 py-4 shadow-stage transition-colors hover:border-border-strong">
        <div className="text-[13px] font-medium text-muted">{t.metrics.queueJobs}</div>
        <div className="mt-2 font-mono text-2xl font-semibold tracking-tight text-ink tabular">
          {renderMetricValue(
            <>
              {activeJobs - queuedJobs}
              <span className="mx-1 text-muted font-normal">/</span>
              {queuedJobs}
              <span className="ml-1.5 text-[13px] font-normal text-muted">
                ({jobs.length} {locale === 'zh' ? '总计' : 'all'})
              </span>
            </>
          )}
        </div>
      </div>

      <div className="rounded-2xl border border-hairline bg-surface px-5 py-4 shadow-stage transition-colors hover:border-border-strong">
        <div className="text-[13px] font-medium text-muted">{t.metrics.providers}</div>
        <div className="mt-2 font-mono text-2xl font-semibold tracking-tight text-ink tabular">
          {renderMetricValue(
            providers.length > 0 ? (
              <div className="flex items-center gap-2">
                <span>{providers.length}</span>
                <span className="truncate text-[13px] font-normal text-muted">
                  {providers.map((p) => p.name).join(' · ')}
                </span>
              </div>
            ) : (
              <span className="text-sm font-medium text-muted">{t.metrics.unavailable}</span>
            )
          )}
        </div>
      </div>
    </section>
  );
};

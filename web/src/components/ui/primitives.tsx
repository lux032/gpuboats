import { Check, Copy, Plugs, WarningCircle, X } from '@phosphor-icons/react';
import React, { useState } from 'react';
import type { AccountRecord, JobRecord, ProviderInfo, RuntimeRecord } from '../../lib/api';
import { copy, type Locale } from '../../lib/i18n';

export type Tone = 'neutral' | 'brand' | 'ok' | 'warn' | 'danger';

export function statusToTone(status: string): Tone {
  switch (status) {
    case 'succeeded':
    case 'active':
    case 'released':
      return 'ok';
    case 'running':
    case 'provisioning':
    case 'uploading':
    case 'downloading':
    case 'queued':
    case 'creating':
    case 'stopping':
    case 'cancel_requested':
    case 'pending':
      return 'warn';
    case 'failed':
    case 'frozen':
    case 'cleanup_unknown':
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
    className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-[11px] font-medium leading-none whitespace-nowrap ${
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
      ? 'bg-brand text-white border border-transparent hover:bg-brand-hover'
      : variant === 'danger'
        ? 'bg-danger text-white border border-transparent hover:opacity-90'
        : variant === 'ghost'
          ? 'bg-transparent text-muted border border-transparent hover:bg-subtle hover:text-ink'
          : 'bg-surface text-ink border border-hairline hover:bg-subtle hover:border-border-strong';

  const sizeCls =
    size === 'sm'
      ? 'h-8 sm:h-7 px-2.5 text-xs gap-1.5'
      : 'h-9 sm:h-8 px-3 text-xs gap-1.5';

  return (
    <button
      type={type}
      className={`inline-flex items-center justify-center rounded-md font-medium transition-colors disabled:opacity-45 disabled:pointer-events-none cursor-pointer ${variantCls} ${sizeCls} ${className}`}
      {...rest}
    />
  );
};

export const Card: React.FC<{
  className?: string;
  children: React.ReactNode;
}> = ({ className = '', children }) => (
  <div className={`rounded-lg border border-hairline bg-surface ${className}`}>{children}</div>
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
      compact ? 'px-5 py-8' : 'px-6 py-14'
    }`}
  >
    <div className="mb-3 flex h-9 w-9 items-center justify-center rounded-md border border-hairline bg-subtle text-muted">
      {icon ?? <Plugs className="h-4 w-4" />}
    </div>
    <h3 className="text-sm font-semibold text-ink">{title}</h3>
    <p className="mt-1 max-w-md text-xs text-muted leading-relaxed">{description}</p>
    {action && <div className="mt-4">{action}</div>}
  </div>
);

export const ErrorNotice: React.FC<{
  title: string;
  message: string;
  copyableText?: string;
  onDismiss?: () => void;
  action?: React.ReactNode;
}> = ({ title, message, copyableText, onDismiss, action }) => {
  const [copied, setCopied] = useState(false);
  return (
    <div
      role="alert"
      className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-danger/30 bg-danger-soft px-4 py-3 text-xs"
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
            <Copy className="h-3.5 w-3.5" />
            {copied ? '已复制' : '复制'}
          </Button>
        )}
        {action}
        {onDismiss && (
          <button
            type="button"
            onClick={onDismiss}
            aria-label="Dismiss error"
            className="rounded p-1 text-danger/70 hover:text-danger cursor-pointer"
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
  <nav
    aria-label="Progress"
    className="rounded-lg border border-hairline bg-surface px-4 py-3"
  >
    <ol className="flex flex-col sm:flex-row sm:items-center gap-3 sm:gap-0">
      {steps.map((s, idx) => {
        const isCurrent = s.id === current;
        const isDone = s.completed !== undefined ? s.completed && !isCurrent : s.id < current;
        const isLast = idx === steps.length - 1;
        return (
          <li
            key={s.id}
            className={`flex items-center ${isLast ? 'sm:flex-none' : 'sm:flex-1'}`}
          >
            <button
              type="button"
              disabled={s.disabled}
              aria-current={isCurrent ? 'step' : undefined}
              onClick={() => onSelect?.(s.id)}
              className="group flex items-center gap-2.5 text-left cursor-pointer disabled:cursor-not-allowed disabled:opacity-50 focus-visible:rounded"
            >
              <span
                className={`flex h-6 w-6 shrink-0 items-center justify-center rounded-full border font-mono text-[11px] font-semibold transition-colors ${
                  isCurrent
                    ? 'border-brand bg-brand text-white'
                    : isDone
                      ? 'border-brand-border bg-brand-soft text-brand'
                      : 'border-hairline bg-subtle text-muted group-hover:border-border-strong group-hover:text-ink'
                }`}
              >
                {isDone ? <Check className="h-3.5 w-3.5" weight="bold" /> : `0${s.id}`}
              </span>
              <span className="min-w-0">
                <span
                  className={`block text-xs font-medium whitespace-nowrap ${
                    isCurrent
                      ? 'text-ink'
                      : isDone
                        ? 'text-secondary'
                        : 'text-muted group-hover:text-ink'
                  }`}
                >
                  {s.label}
                </span>
                {s.description && (
                  <span className="hidden md:block text-[11px] text-muted truncate">
                    {s.description}
                  </span>
                )}
              </span>
            </button>
            {!isLast && (
              <div
                className={`hidden sm:block mx-4 h-px flex-1 ${
                  isDone ? 'bg-brand/40' : 'bg-hairline'
                }`}
              />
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

  const knownBalances = accounts.filter((a) => a.cu_balance !== null);
  const totalBalance = knownBalances.reduce((sum, a) => sum + (a.cu_balance ?? 0), 0);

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
      return <span className="inline-block h-5 w-16 rounded bg-subtle animate-pulse" />;
    }
    return content;
  };

  return (
    <section
      aria-label={locale === 'zh' ? '核心资源概览' : 'Core Resource Overview'}
      className="grid grid-cols-2 lg:grid-cols-4 gap-px overflow-hidden rounded-lg border border-hairline bg-hairline"
    >
      <div className="bg-surface px-4 py-3.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[11px] font-medium text-muted">{t.metrics.balance}</span>
          {connected && !isError && frozenCount > 0 && (
            <Badge tone="danger">{frozenCount} Frozen</Badge>
          )}
        </div>
        <div className="mt-1.5 font-mono text-xl font-semibold tracking-tight text-ink tabular">
          {renderMetricValue(
            knownBalances.length > 0 ? (
              <>
                {totalBalance.toFixed(1)}
                <span className="ml-1 text-xs font-normal text-muted">CU</span>
              </>
            ) : (
              <span className="text-sm font-medium text-muted">{t.metrics.unavailable}</span>
            )
          )}
        </div>
      </div>

      <div className="bg-surface px-4 py-3.5">
        <div className="text-[11px] font-medium text-muted">{t.metrics.activeRuntimes}</div>
        <div className="mt-1.5 font-mono text-xl font-semibold tracking-tight text-ink tabular">
          {renderMetricValue(
            <>
              {activeRuntimes}
              <span className="ml-1.5 text-xs font-normal text-muted">
                / {runtimes.length} {locale === 'zh' ? '条记录' : 'total'}
              </span>
            </>
          )}
        </div>
      </div>

      <div className="bg-surface px-4 py-3.5">
        <div className="text-[11px] font-medium text-muted">{t.metrics.queueJobs}</div>
        <div className="mt-1.5 font-mono text-xl font-semibold tracking-tight text-ink tabular">
          {renderMetricValue(
            <>
              {activeJobs - queuedJobs}
              <span className="mx-1 text-muted font-normal">/</span>
              {queuedJobs}
              <span className="ml-1.5 text-xs font-normal text-muted">
                ({jobs.length} {locale === 'zh' ? '总计' : 'all'})
              </span>
            </>
          )}
        </div>
      </div>

      <div className="bg-surface px-4 py-3.5">
        <div className="text-[11px] font-medium text-muted">{t.metrics.providers}</div>
        <div className="mt-1.5 font-mono text-xl font-semibold tracking-tight text-ink tabular">
          {renderMetricValue(
            providers.length > 0 ? (
              <div className="flex items-center gap-2">
                <span>{providers.length}</span>
                <span className="truncate text-[11px] font-normal text-muted">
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

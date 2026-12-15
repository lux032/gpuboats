import {
  CaretDown,
  CheckCircle,
  Info,
  ShieldCheck,
  Warning,
} from '@phosphor-icons/react';
import React, { useEffect, useRef, useState } from 'react';
import {
  type A2UIActionEvent,
  type A2UISurfaceState,
  COST_BEARING_ACTIONS,
  MAX_RENDERED_NODES,
  MAX_TREE_DEPTH,
  resolveBinding,
} from '../lib/a2ui';
import type { Locale } from '../lib/i18n';

interface A2UISurfaceProps {
  surface: A2UISurfaceState;
  locale?: Locale;
  onDataChange: (key: string, value: unknown) => void;
  onAction: (event: A2UIActionEvent) => Promise<void> | void;
  busyActionId?: string | null;
  borderless?: boolean;
}

export const A2UISurface: React.FC<A2UISurfaceProps> = ({
  surface,
  locale = 'zh',
  onDataChange,
  onAction,
  busyActionId,
  borderless = false,
}) => {
  const [pendingConfirm, setPendingConfirm] = useState<{
    actionId: string;
    snapshotJson: string;
    snapshot: Record<string, unknown>;
  } | null>(null);
  const [confirmInvalidated, setConfirmInvalidated] = useState(false);
  const confirmBoxRef = useRef<HTMLDivElement | null>(null);

  const currentModelJson = JSON.stringify(surface.dataModel);

  useEffect(() => {
    setPendingConfirm((prev) => {
      if (prev && prev.snapshotJson !== currentModelJson) {
        setConfirmInvalidated(true);
      }
      return null;
    });
  }, [surface.surfaceId, currentModelJson]);

  useEffect(() => {
    if (pendingConfirm && confirmBoxRef.current) {
      confirmBoxRef.current.focus();
    }
  }, [pendingConfirm]);

  let renderedCount = 0;

  const renderNode = (nodeId: string, depth: number): React.ReactNode => {
    if (depth > MAX_TREE_DEPTH || renderedCount >= MAX_RENDERED_NODES) return null;
    if (!Object.hasOwn(surface.components, nodeId)) return null;
    const node = surface.components[nodeId];
    if (!node) return null;
    renderedCount += 1;
    const props = node.props ?? {};
    const children = (node.children ?? []).map((cid) => (
      <React.Fragment key={cid}>{renderNode(cid, depth + 1)}</React.Fragment>
    ));

    switch (node.type) {
      case 'Column': {
        const gap = props.gap === 'sm' ? 'gap-2.5' : props.gap === 'lg' ? 'gap-5' : 'gap-3.5';
        return <div className={`flex flex-col ${gap}`}>{children}</div>;
      }
      case 'Row': {
        const justify = props.justify === 'between' ? 'justify-between' : 'justify-start';
        return (
          <div className={`flex flex-wrap items-center gap-2.5 ${justify}`}>{children}</div>
        );
      }
      case 'Heading': {
        const text = String(resolveBinding(props.text, surface.dataModel) ?? '');
        const level = props.level === 2 ? 2 : 3;
        return level === 2 ? (
          <h2 className="text-base font-semibold tracking-tight text-ink leading-snug">
            {text}
          </h2>
        ) : (
          <h3 className="text-[15px] font-semibold tracking-tight text-ink">{text}</h3>
        );
      }
      case 'Text': {
        const text = String(resolveBinding(props.text, surface.dataModel) ?? '');
        const tone = props.tone === 'muted' ? 'text-muted' : 'text-secondary';
        const mono = props.mono ? 'font-mono text-sm tabular' : 'text-sm leading-relaxed';
        return <p className={`${tone} ${mono}`}>{text}</p>;
      }
      case 'Divider':
        return <hr className="border-hairline" />;
      case 'Badge': {
        const label = String(resolveBinding(props.label, surface.dataModel) ?? '');
        const tone = String(props.tone ?? 'neutral');
        const cls =
          tone === 'ok'
            ? 'bg-ok-soft text-ok border-ok/25'
            : tone === 'warn'
              ? 'bg-warn-soft text-warn border-warn/25'
              : tone === 'danger'
                ? 'bg-danger-soft text-danger border-danger/25'
                : tone === 'signal' || tone === 'brand'
                  ? 'bg-brand-soft text-brand border-brand-border'
                  : 'bg-subtle text-secondary border-hairline';
        return (
          <span
            className={`inline-flex items-center rounded border px-1.5 py-0.5 font-mono text-sm font-medium leading-none ${cls}`}
          >
            {label}
          </span>
        );
      }
      case 'Banner': {
        const tone = String(props.tone ?? 'info');
        const title = String(resolveBinding(props.title, surface.dataModel) ?? '');
        const body = String(resolveBinding(props.body, surface.dataModel) ?? '');
        const Icon =
          tone === 'danger' ? Warning : tone === 'ok' ? CheckCircle : Info;
        const borderCls =
          tone === 'danger'
            ? 'border-danger/25 bg-danger-soft text-danger'
            : tone === 'ok'
              ? 'border-ok/25 bg-ok-soft text-ok'
              : 'border-hairline bg-subtle text-ink';
        return (
          <div className={`flex items-start gap-2.5 rounded-xl border p-3.5 ${borderCls}`}>
            <Icon className="mt-0.5 h-4 w-4 shrink-0" weight="fill" />
            <div className="min-w-0 space-y-0.5">
              <div className="text-sm font-semibold">{title}</div>
              {body && <p className="text-sm leading-relaxed opacity-90">{body}</p>}
            </div>
          </div>
        );
      }
      case 'MetricStrip': {
        const items = Array.isArray(props.items)
          ? (props.items as Array<{ label: string; value: string; unit?: string }>)
          : [];
        return (
          <div className="grid grid-cols-2 divide-x divide-hairline overflow-hidden rounded-xl border border-hairline bg-canvas">
            {items.map((it, idx) => (
              <div key={idx} className="px-3 py-2.5">
                <div className="text-[13px] font-medium text-muted">{it.label}</div>
                <div className="mt-0.5 font-mono text-[15px] font-semibold text-ink tabular">
                  {String(resolveBinding(it.value, surface.dataModel) ?? '')}
                  {it.unit && (
                    <span className="ml-1 text-[13px] font-normal text-muted">{it.unit}</span>
                  )}
                </div>
              </div>
            ))}
          </div>
        );
      }
      case 'KeyValueTable': {
        const rows = Array.isArray(props.rows)
          ? (props.rows as Array<{ key: string; value: string }>)
          : [];
        return (
          <dl className="divide-y divide-hairline rounded-md border border-hairline bg-canvas text-sm">
            {rows.map((r, i) => (
              <div key={i} className="flex items-center justify-between gap-4 px-3 py-2">
                <dt className="shrink-0 text-muted">{r.key}</dt>
                <dd className="truncate font-mono text-ink tabular" title={String(resolveBinding(r.value, surface.dataModel) ?? '')}>
                  {String(resolveBinding(r.value, surface.dataModel) ?? '')}
                </dd>
              </div>
            ))}
          </dl>
        );
      }
      case 'FormField': {
        const bindKey = String(props.bind ?? '');
        const label = String(props.label ?? bindKey);
        const fieldType = String(props.fieldType ?? 'text');
        const options = Array.isArray(props.options) ? (props.options as string[]) : [];
        const placeholder = String(props.placeholder ?? '');
        const current = surface.dataModel[bindKey];

        if (fieldType === 'boolean') {
          return (
            <label className="flex cursor-pointer items-center justify-between rounded-md border border-hairline bg-canvas px-3 py-2 text-sm">
              <span className="font-medium text-ink">{label}</span>
              <input
                type="checkbox"
                checked={Boolean(current)}
                onChange={(e) => onDataChange(bindKey, e.target.checked)}
                className="h-3.5 w-3.5 accent-brand"
              />
            </label>
          );
        }

        if (fieldType === 'select') {
          return (
            <label className="block space-y-1">
              <span className="block text-sm font-medium text-secondary">{label}</span>
              <div className="relative">
                <select
                  value={String(current ?? options[0] ?? '')}
                  onChange={(e) => onDataChange(bindKey, e.target.value)}
                  className="h-10 w-full appearance-none rounded-xl border border-hairline bg-canvas pl-3 pr-8 font-mono text-sm text-ink transition-colors hover:border-border-strong focus:border-brand focus:bg-surface focus:outline-none"
                >
                  {options.map((opt) => (
                    <option key={opt} value={opt}>
                      {opt}
                    </option>
                  ))}
                </select>
                <CaretDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
              </div>
            </label>
          );
        }

        return (
          <label className="block space-y-1">
            <span className="block text-sm font-medium text-secondary">{label}</span>
            <input
              type={fieldType === 'number' ? 'number' : 'text'}
              value={current === undefined || current === null ? '' : String(current)}
              placeholder={placeholder}
              onChange={(e) => {
                if (fieldType === 'number') {
                  const rawVal = e.target.value.trim();
                  if (rawVal === '') {
                    onDataChange(bindKey, '');
                  } else {
                    const num = Number(rawVal);
                    onDataChange(bindKey, Number.isFinite(num) ? num : '');
                  }
                } else {
                  onDataChange(bindKey, e.target.value);
                }
              }}
              className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink placeholder:text-muted/60 transition-colors hover:border-border-strong focus:border-brand focus:bg-surface focus:outline-none"
            />
          </label>
        );
      }
      case 'ActionButton': {
        const actionId = String(props.actionId ?? node.id);
        const label = String(props.label ?? (locale === 'zh' ? '执行' : 'Execute'));
        const confirmLabel = String(
          props.confirmLabel ??
            props.confirmMessage ??
            (locale === 'zh' ? '请确认执行此操作' : 'Confirm execution')
        );
        const requiresConfirmation =
          Boolean(props.requiresConfirmation) || COST_BEARING_ACTIONS.has(actionId);
        const variant = String(props.variant ?? 'primary');
        const payload = (props.payload as Record<string, unknown>) ?? {};
        const isBusy = busyActionId === actionId;
        const isConfirming =
          pendingConfirm !== null &&
          pendingConfirm.actionId === actionId &&
          pendingConfirm.snapshotJson === currentModelJson;

        const baseCls =
          variant === 'secondary'
            ? 'border border-hairline bg-surface text-ink hover:bg-subtle hover:border-border-strong'
            : variant === 'danger'
              ? 'bg-danger text-white hover:opacity-90'
              : 'bg-brand text-white hover:bg-brand-hover';

        if (requiresConfirmation && isConfirming) {
          return (
            <div
              ref={confirmBoxRef}
              tabIndex={-1}
              role="alert"
              aria-live="assertive"
              className="flex flex-wrap items-center gap-2 rounded-md border border-brand-border bg-brand-soft p-2.5 focus:outline-none"
            >
              <ShieldCheck className="h-4 w-4 shrink-0 text-brand" weight="duotone" />
              <span className="flex-1 min-w-[160px] text-sm font-medium text-ink leading-snug">
                {confirmLabel}
              </span>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={() => {
                    const frozen = pendingConfirm.snapshot;
                    setPendingConfirm(null);
                    setConfirmInvalidated(false);
                    void onAction({
                      surfaceId: surface.surfaceId,
                      actionId,
                      requiresConfirmation,
                      payload,
                      dataModel: frozen,
                    });
                  }}
                  className="h-10 rounded-xl bg-brand px-3.5 text-sm font-medium text-white shadow-cta transition-all active:scale-[0.985] hover:bg-brand-hover disabled:opacity-50 cursor-pointer"
                >
                  {isBusy
                    ? locale === 'zh'
                      ? '执行中...'
                      : 'Running...'
                    : locale === 'zh'
                      ? '确认启动'
                      : 'Confirm'}
                </button>
                <button
                  type="button"
                  onClick={() => setPendingConfirm(null)}
                  className="h-8 rounded-md px-2.5 text-sm text-muted hover:text-ink cursor-pointer"
                >
                  {locale === 'zh' ? '返回修改' : 'Cancel'}
                </button>
              </div>
            </div>
          );
        }

        return (
          <div className="space-y-2">
            {confirmInvalidated && requiresConfirmation && (
              <p role="status" className="text-[13px] text-warn">
                {locale === 'zh'
                  ? '配置已变更，原待确认状态已取消，请重新核对后确认。'
                  : 'Configuration changed; previous confirmation was cleared. Please re-confirm.'}
              </p>
            )}
            <button
              type="button"
              disabled={isBusy}
              onClick={() => {
                setConfirmInvalidated(false);
                if (requiresConfirmation) {
                  const cloned = JSON.parse(currentModelJson) as Record<string, unknown>;
                  setPendingConfirm({
                    actionId,
                    snapshotJson: currentModelJson,
                    snapshot: cloned,
                  });
                } else {
                  void onAction({
                    surfaceId: surface.surfaceId,
                    actionId,
                    requiresConfirmation,
                    payload,
                    dataModel: surface.dataModel,
                  });
                }
              }}
              className={`inline-flex h-10 w-full items-center justify-center rounded-xl px-4 text-sm font-medium transition-all active:scale-[0.985] disabled:opacity-50 cursor-pointer ${
                variant === 'primary' ? 'shadow-cta ' : ''
              }${baseCls}`}
            >
              {isBusy
                ? locale === 'zh'
                  ? '执行中...'
                  : 'Running...'
                : label}
            </button>
          </div>
        );
      }
      default:
        return null;
    }
  };

  return (
    <div
      data-a2ui-surface={surface.surfaceId}
      data-a2ui-catalog={surface.catalogVersion}
      className={
        borderless
          ? 'animate-panel'
          : 'animate-panel rounded-2xl border border-hairline bg-surface p-6 shadow-stage'
      }
    >
      {renderNode(surface.rootId, 0)}
    </div>
  );
};

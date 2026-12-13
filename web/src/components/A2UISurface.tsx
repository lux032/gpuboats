import React, { useEffect, useState } from 'react';
import { AlertTriangle, CheckCircle2, ChevronDown, Info, ShieldCheck } from 'lucide-react';
import {
  type A2UIActionEvent,
  type A2UISurfaceState,
  COST_BEARING_ACTIONS,
  MAX_RENDERED_NODES,
  MAX_TREE_DEPTH,
  resolveBinding,
} from '../lib/a2ui';

interface A2UISurfaceProps {
  surface: A2UISurfaceState;
  onDataChange: (key: string, value: unknown) => void;
  onAction: (event: A2UIActionEvent) => Promise<void> | void;
  busyActionId?: string | null;
}

export const A2UISurface: React.FC<A2UISurfaceProps> = ({
  surface,
  onDataChange,
  onAction,
  busyActionId,
}) => {
  const [pendingConfirm, setPendingConfirm] = useState<{
    actionId: string;
    snapshotJson: string;
    snapshot: Record<string, unknown>;
  } | null>(null);

  const currentModelJson = JSON.stringify(surface.dataModel);

  useEffect(() => {
    setPendingConfirm(null);
  }, [surface.surfaceId, currentModelJson]);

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
        const gap = props.gap === 'sm' ? 'gap-2.5' : props.gap === 'lg' ? 'gap-6' : 'gap-4';
        return <div className={`flex flex-col ${gap}`}>{children}</div>;
      }
      case 'Row': {
        const justify =
          props.justify === 'between' ? 'justify-between' : 'justify-start';
        return (
          <div className={`flex flex-wrap items-center gap-3 ${justify}`}>
            {children}
          </div>
        );
      }
      case 'Heading': {
        const text = String(resolveBinding(props.text, surface.dataModel) ?? '');
        const level = props.level === 2 ? 2 : 3;
        return level === 2 ? (
          <h2 className="font-display text-2xl tracking-[-0.02em] text-ink leading-tight">
            {text}
          </h2>
        ) : (
          <h3 className="text-sm font-semibold tracking-[-0.01em] text-ink">
            {text}
          </h3>
        );
      }
      case 'Text': {
        const text = String(resolveBinding(props.text, surface.dataModel) ?? '');
        const tone = props.tone === 'muted' ? 'text-muted' : 'text-ink';
        const mono = props.mono ? 'font-mono text-xs tabular' : 'text-sm leading-relaxed';
        return <p className={`${tone} ${mono}`}>{text}</p>;
      }
      case 'Divider':
        return <hr className="border-hairline" />;
      case 'Badge': {
        const label = String(resolveBinding(props.label, surface.dataModel) ?? '');
        const tone = String(props.tone ?? 'neutral');
        const cls =
          tone === 'ok'
            ? 'bg-ok/10 text-ok border-ok/25'
            : tone === 'warn'
              ? 'bg-warn/10 text-warn border-warn/25'
              : tone === 'danger'
                ? 'bg-danger/10 text-danger border-danger/25'
                : tone === 'signal'
                  ? 'bg-signal-soft text-signal border-signal/25'
                  : 'bg-subtle text-muted border-hairline';
        return (
          <span
            className={`inline-flex items-center rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-medium ${cls}`}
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
          tone === 'danger'
            ? AlertTriangle
            : tone === 'ok'
              ? CheckCircle2
              : Info;
        const borderCls =
          tone === 'danger'
            ? 'border-danger/35 bg-danger/5 text-danger'
            : tone === 'ok'
              ? 'border-ok/35 bg-ok/5 text-ok'
              : 'border-hairline bg-subtle/60 text-ink';
        return (
          <div className={`flex items-start gap-3 rounded-xl border p-3.5 ${borderCls}`}>
            <Icon className="mt-0.5 h-4 w-4 shrink-0" strokeWidth={1.75} />
            <div className="min-w-0 space-y-1">
              <div className="text-sm font-semibold">{title}</div>
              {body && <p className="text-xs leading-relaxed opacity-85">{body}</p>}
            </div>
          </div>
        );
      }
      case 'MetricStrip': {
        const items = Array.isArray(props.items)
          ? (props.items as Array<{ label: string; value: string; unit?: string }>)
          : [];
        return (
          <div className="grid grid-cols-2 divide-x divide-hairline rounded-xl border border-hairline bg-canvas/60">
            {items.map((it, idx) => (
              <div key={idx} className="px-3.5 py-2.5">
                <div className="text-[11px] font-medium text-muted">{it.label}</div>
                <div className="mt-0.5 font-mono text-base font-medium text-ink tabular">
                  {String(resolveBinding(it.value, surface.dataModel) ?? '')}
                  {it.unit && (
                    <span className="ml-1 text-xs font-normal text-muted">{it.unit}</span>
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
          <dl className="divide-y divide-hairline rounded-xl border border-hairline text-xs">
            {rows.map((r, i) => (
              <div key={i} className="flex items-center justify-between gap-4 px-3.5 py-2">
                <dt className="text-muted">{r.key}</dt>
                <dd className="truncate font-mono text-ink tabular">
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
            <label className="flex cursor-pointer items-center justify-between rounded-xl border border-hairline bg-canvas/50 px-3.5 py-2.5 text-sm">
              <span className="font-medium text-ink">{label}</span>
              <input
                type="checkbox"
                checked={Boolean(current)}
                onChange={(e) => onDataChange(bindKey, e.target.checked)}
                className="h-4 w-4 accent-signal"
              />
            </label>
          );
        }

        if (fieldType === 'select') {
          return (
            <label className="block space-y-1.5">
              <span className="block text-xs font-medium text-muted">{label}</span>
              <div className="relative">
                <select
                  value={String(current ?? options[0] ?? '')}
                  onChange={(e) => onDataChange(bindKey, e.target.value)}
                  className="w-full appearance-none rounded-xl border border-hairline bg-surface py-2 pl-3 pr-9 font-mono text-xs text-ink transition-colors hover:border-muted/60"
                >
                  {options.map((opt) => (
                    <option key={opt} value={opt}>
                      {opt}
                    </option>
                  ))}
                </select>
                <ChevronDown
                  className="pointer-events-none absolute right-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted"
                  strokeWidth={1.75}
                />
              </div>
            </label>
          );
        }

        return (
          <label className="block space-y-1.5">
            <span className="block text-xs font-medium text-muted">{label}</span>
            <input
              type={fieldType === 'number' ? 'number' : 'text'}
              value={current === undefined || current === null ? '' : String(current)}
              placeholder={placeholder}
              onChange={(e) => {
                if (fieldType === 'number') {
                  const num = Number(e.target.value);
                  onDataChange(bindKey, Number.isNaN(num) ? '' : num);
                } else {
                  onDataChange(bindKey, e.target.value);
                }
              }}
              className="w-full rounded-xl border border-hairline bg-surface px-3 py-2 font-mono text-xs text-ink placeholder:text-muted/60 transition-colors hover:border-muted/60"
            />
          </label>
        );
      }
      case 'ActionButton': {
        const actionId = String(props.actionId ?? node.id);
        const label = String(props.label ?? 'Execute');
        const confirmLabel = String(props.confirmLabel ?? 'Confirm execution');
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
            ? 'border border-hairline bg-surface text-ink hover:bg-subtle'
            : variant === 'danger'
              ? 'bg-danger text-white hover:opacity-90'
              : 'bg-signal text-white hover:opacity-95';

        if (requiresConfirmation && isConfirming) {
          return (
            <div className="flex items-center gap-2 rounded-xl border border-signal/35 bg-signal-soft/70 p-2">
              <ShieldCheck className="h-4 w-4 shrink-0 text-signal" />
              <span className="flex-1 text-xs font-medium text-ink">{confirmLabel}</span>
              <button
                type="button"
                disabled={isBusy}
                onClick={() => {
                  const frozen = pendingConfirm.snapshot;
                  setPendingConfirm(null);
                  void onAction({
                    surfaceId: surface.surfaceId,
                    actionId,
                    requiresConfirmation,
                    payload,
                    dataModel: frozen,
                  });
                }}
                className="rounded-lg bg-signal px-3 py-1.5 text-xs font-semibold text-white transition-opacity hover:opacity-90 disabled:opacity-50"
              >
                {isBusy ? '...' : 'Confirm'}
              </button>
              <button
                type="button"
                onClick={() => setPendingConfirm(null)}
                className="rounded-lg px-2 py-1.5 text-xs text-muted hover:text-ink"
              >
                Cancel
              </button>
            </div>
          );
        }

        return (
          <button
            type="button"
            disabled={isBusy}
            onClick={() => {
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
            className={`inline-flex items-center justify-center rounded-xl px-4 py-2 text-xs font-semibold tracking-wide transition-all duration-200 disabled:opacity-50 ${baseCls}`}
          >
            {isBusy ? 'Running...' : label}
          </button>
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
      className="animate-surface rounded-2xl border border-hairline bg-surface p-5"
    >
      {renderNode(surface.rootId, 0)}
    </div>
  );
};

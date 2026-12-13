import { Key, Plugs, PlugsConnected, X } from '@phosphor-icons/react';
import React, { useEffect, useState } from 'react';
import { copy, type Locale } from '../lib/i18n';
import { Badge, Button } from './ui/primitives';

interface ConnectionModalProps {
  open: boolean;
  onClose: () => void;
  locale: Locale;
  connected: boolean;
  authError: boolean;
  initialKey: string;
  initialRemember: boolean;
  onConnect: (key: string, remember: boolean) => void;
  onDisconnect: () => void;
}

export const ConnectionModal: React.FC<ConnectionModalProps> = ({
  open,
  onClose,
  locale,
  connected,
  authError,
  initialKey,
  initialRemember,
  onConnect,
  onDisconnect,
}) => {
  const [keyInput, setKeyInput] = useState(initialKey);
  const [remember, setRemember] = useState(initialRemember);
  const t = copy[locale];

  useEffect(() => {
    if (open) {
      setKeyInput(initialKey);
      setRemember(initialRemember);
    }
  }, [open, initialKey, initialRemember]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="connection-modal-title"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-md rounded-lg border border-hairline bg-surface animate-panel">
        <div className="flex items-center justify-between border-b border-hairline px-5 py-4">
          <div className="flex items-center gap-2">
            {connected && !authError ? (
              <PlugsConnected className="h-4 w-4 text-ok" weight="duotone" />
            ) : (
              <Plugs className="h-4 w-4 text-brand" weight="duotone" />
            )}
            <h2 id="connection-modal-title" className="text-sm font-semibold text-ink">
              {t.auth.title}
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close"
            className="rounded-md p-1 text-muted hover:bg-subtle hover:text-ink transition-colors cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form
          className="p-5 space-y-4"
          onSubmit={(e) => {
            e.preventDefault();
            const trimmed = keyInput.trim();
            if (!trimmed) return;
            onConnect(trimmed, remember);
            onClose();
          }}
        >
          <div className="flex items-center justify-between rounded-md border border-hairline bg-subtle px-3 py-2 text-xs">
            <span className="text-muted">
              {locale === 'zh' ? '当前连接状态' : 'Connection Status'}
            </span>
            <Badge
              tone={!connected ? 'neutral' : authError ? 'danger' : 'ok'}
              mono={false}
            >
              {!connected
                ? t.auth.disconnected
                : authError
                  ? t.auth.authError
                  : t.auth.connected}
            </Badge>
          </div>

          <p className="text-xs text-muted leading-relaxed">{t.auth.desc}</p>

          <label className="block space-y-1.5">
            <span className="flex items-center gap-1.5 text-xs font-medium text-secondary">
              <Key className="h-3.5 w-3.5 text-muted" />
              Bearer API Key
            </span>
            <input
              type="password"
              autoFocus
              value={keyInput}
              onChange={(e) => setKeyInput(e.target.value)}
              placeholder={t.auth.placeholder}
              className="h-9 w-full rounded-md border border-hairline bg-canvas px-3 font-mono text-xs text-ink placeholder:text-muted/60 focus:border-brand focus:outline-none"
            />
          </label>

          <label className="flex items-start gap-2 text-xs text-muted cursor-pointer select-none">
            <input
              type="checkbox"
              checked={remember}
              onChange={(e) => setRemember(e.target.checked)}
              className="mt-0.5 h-3.5 w-3.5 rounded border-hairline accent-brand"
            />
            <span className="leading-snug">{t.auth.remember}</span>
          </label>

          <div className="flex items-center justify-between gap-2 border-t border-hairline pt-4">
            {connected ? (
              <Button
                variant="ghost"
                size="sm"
                className="text-danger hover:text-danger"
                onClick={() => {
                  onDisconnect();
                  onClose();
                }}
              >
                {t.auth.disconnect}
              </Button>
            ) : (
              <span className="font-mono text-[11px] text-muted">
                {locale === 'zh' ? '默认同源 /api/v1' : 'Same-origin /api/v1'}
              </span>
            )}
            <div className="flex items-center gap-2">
              <Button variant="secondary" onClick={onClose}>
                {locale === 'zh' ? '取消' : 'Cancel'}
              </Button>
              <Button type="submit" variant="primary" disabled={!keyInput.trim()}>
                {t.auth.connect}
              </Button>
            </div>
          </div>
        </form>
      </div>
    </div>
  );
};

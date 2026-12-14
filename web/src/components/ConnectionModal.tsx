import {
  CheckCircle,
  Key,
  Plugs,
  PlugsConnected,
  WarningCircle,
  X,
} from '@phosphor-icons/react';
import React, { useEffect, useRef, useState } from 'react';
import { ApiClient, ApiError, type ConnectionProbeResult } from '../lib/api';
import { copy, type Locale } from '../lib/i18n';
import { useFocusTrap } from '../lib/useFocusTrap';
import { Badge, Button } from './ui/primitives';

export type ConnectionState =
  | 'disconnected'
  | 'connecting'
  | 'connected'
  | 'auth_error'
  | 'network_error';

interface ConnectionModalProps {
  open: boolean;
  onClose: () => void;
  locale: Locale;
  connectionState: ConnectionState;
  hasAdminScope: boolean;
  initialKey: string;
  initialRemember: boolean;
  onVerifiedConnect: (
    key: string,
    remember: boolean,
    probe: ConnectionProbeResult
  ) => void;
  onDisconnect: () => void;
}

export const ConnectionModal: React.FC<ConnectionModalProps> = ({
  open,
  onClose,
  locale,
  connectionState,
  hasAdminScope,
  initialKey,
  initialRemember,
  onVerifiedConnect,
  onDisconnect,
}) => {
  const [keyInput, setKeyInput] = useState(initialKey);
  const [remember, setRemember] = useState(initialRemember);
  const [verifying, setVerifying] = useState(false);
  const [verifyError, setVerifyError] = useState<{
    title: string;
    detail: string;
  } | null>(null);
  const dialogRef = useRef<HTMLDivElement | null>(null);
  useFocusTrap(dialogRef, open);
  const t = copy[locale];

  useEffect(() => {
    if (open) {
      setKeyInput(initialKey);
      setRemember(initialRemember);
      setVerifyError(null);
      setVerifying(false);
    }
  }, [open, initialKey, initialRemember]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !verifying) onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, verifying, onClose]);

  if (!open) return null;

  const connected = connectionState === 'connected';

  const statusTone =
    connectionState === 'connected'
      ? 'ok'
      : connectionState === 'connecting'
        ? 'warn'
        : connectionState === 'auth_error' || connectionState === 'network_error'
          ? 'danger'
          : 'neutral';

  const statusLabel =
    connectionState === 'connected'
      ? t.auth.connected
      : connectionState === 'connecting'
        ? t.auth.connecting
        : connectionState === 'auth_error'
          ? t.auth.authError
          : connectionState === 'network_error'
            ? t.auth.networkError
            : t.auth.disconnected;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = keyInput.trim();
    if (!trimmed || verifying) return;
    setVerifying(true);
    setVerifyError(null);
    try {
      const probe = await new ApiClient(trimmed).probeConnection();
      onVerifiedConnect(trimmed, remember, probe);
      onClose();
    } catch (err) {
      if (err instanceof ApiError) {
        if (err.isNetworkError || err.status >= 500) {
          setVerifyError({
            title:
              locale === 'zh' ? '控制平面不可达或服务异常' : 'Control Plane Unreachable',
            detail: err.message,
          });
        } else if (err.status === 401) {
          setVerifyError({
            title: locale === 'zh' ? 'API Key 无效或已吊销' : 'Invalid or Revoked API Key',
            detail: err.message,
          });
        } else if (err.status === 403) {
          setVerifyError({
            title: locale === 'zh' ? '权限不足' : 'Insufficient Scope',
            detail: err.message,
          });
        } else {
          setVerifyError({
            title: locale === 'zh' ? '连接验证失败' : 'Verification Failed',
            detail: err.message,
          });
        }
      } else {
        setVerifyError({
          title: locale === 'zh' ? '连接验证失败' : 'Verification Failed',
          detail: err instanceof Error ? err.message : String(err),
        });
      }
    } finally {
      setVerifying(false);
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="connection-modal-title"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 backdrop-blur-[2px] p-4"
      onClick={(e) => {
        if (e.target === e.currentTarget && !verifying) onClose();
      }}
    >
      <div
        ref={dialogRef}
        className="w-full max-w-md rounded-2xl border border-hairline bg-surface shadow-popover animate-popover-in"
      >
        <div className="flex items-center justify-between border-b border-hairline px-5 py-4">
          <div className="flex items-center gap-2">
            {connected ? (
              <PlugsConnected className="h-4 w-4 text-ok" weight="duotone" />
            ) : (
              <Plugs className="h-4 w-4 text-brand" weight="duotone" />
            )}
            <h2 id="connection-modal-title" className="text-[15px] font-semibold text-ink">
              {t.auth.title}
            </h2>
          </div>
          <button
            type="button"
            disabled={verifying}
            onClick={onClose}
            aria-label={locale === 'zh' ? '关闭弹窗' : 'Close dialog'}
            className="rounded-md p-1 text-muted hover:bg-subtle hover:text-ink transition-colors cursor-pointer disabled:opacity-45"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form className="p-5 space-y-4" onSubmit={(e) => void handleSubmit(e)}>
          <div className="flex items-center justify-between gap-2 rounded-md border border-hairline bg-subtle px-3 py-2 text-sm">
            <span className="text-muted">
              {locale === 'zh' ? '当前连接状态' : 'Connection Status'}
            </span>
            <div className="flex items-center gap-1.5">
              <Badge tone={statusTone} mono={false}>
                {statusLabel}
              </Badge>
              {connected && (
                <Badge tone={hasAdminScope ? 'ok' : 'warn'} mono={false}>
                  {hasAdminScope
                    ? 'Admin'
                    : locale === 'zh'
                      ? '只读/普通 Key'
                      : 'Scoped Key'}
                </Badge>
              )}
            </div>
          </div>

          <p className="text-sm text-muted leading-relaxed">{t.auth.desc}</p>

          <div className="rounded-md border border-hairline bg-canvas px-3 py-2 text-[13px] text-muted space-y-1">
            <div className="font-medium text-secondary">
              {locale === 'zh' ? '如何获取本地 Admin Key？' : 'Where to find your Admin Key'}
            </div>
            <p className="leading-relaxed">
              {locale === 'zh'
                ? '启动 colab-casa up 后终端会打印密钥，同时保存在数据目录的 .bootstrap_api_key 文件中。本页面仅请求同源 /api/v1 接口。'
                : 'Printed on colab-casa up startup and stored in <data-dir>/.bootstrap_api_key. Requests target same-origin /api/v1 only.'}
            </p>
          </div>

          {verifyError && (
            <div
              role="alert"
              className="flex items-start gap-2 rounded-md border border-danger/35 bg-danger-soft px-3 py-2.5 text-sm text-danger"
            >
              <WarningCircle className="mt-0.5 h-4 w-4 shrink-0" weight="fill" />
              <div className="min-w-0 space-y-0.5">
                <div className="font-semibold">{verifyError.title}</div>
                <div className="text-[13px] text-secondary break-words">
                  {verifyError.detail}
                </div>
              </div>
            </div>
          )}

          {connected && !hasAdminScope && !verifyError && (
            <div className="flex items-start gap-2 rounded-md border border-warn/30 bg-warn-soft px-3 py-2 text-[13px] text-warn">
              <CheckCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" weight="fill" />
              <span>
                {locale === 'zh'
                  ? '当前 Key 可查看与运行任务，但缺少 admin 作用域（无法登记/解冻账号）。如需完整管理权限，请更换为 Admin Key。'
                  : 'Connected with a non-admin key. Account registration & unfreeze require an admin key.'}
              </span>
            </div>
          )}

          <label className="block space-y-1.5">
            <span className="flex items-center gap-1.5 text-sm font-medium text-secondary">
              <Key className="h-3.5 w-3.5 text-muted" />
              Bearer API Key
            </span>
            <input
              type="password"
              autoFocus
              disabled={verifying}
              value={keyInput}
              onChange={(e) => {
                setKeyInput(e.target.value);
                if (verifyError) setVerifyError(null);
              }}
              placeholder={t.auth.placeholder}
              className="h-10 w-full rounded-xl border border-hairline bg-canvas px-3 font-mono text-sm text-ink placeholder:text-muted/60 focus:border-brand focus:bg-surface focus:outline-none disabled:opacity-60 transition-colors"
            />
          </label>

          <label className="flex items-start gap-2 text-sm text-muted cursor-pointer select-none">
            <input
              type="checkbox"
              disabled={verifying}
              checked={remember}
              onChange={(e) => setRemember(e.target.checked)}
              className="mt-0.5 h-3.5 w-3.5 rounded border-hairline accent-brand"
            />
            <span className="leading-snug">
              {t.auth.remember}
              <span className="block text-[13px] text-muted/80 mt-0.5">
                {locale === 'zh'
                  ? '仅建议在个人受信任设备上勾选；共用电脑请取消勾选。'
                  : 'Recommended on personal trusted devices only.'}
              </span>
            </span>
          </label>

          <div className="flex items-center justify-between gap-2 border-t border-hairline pt-4">
            {connectionState !== 'disconnected' ? (
              <Button
                variant="ghost"
                size="sm"
                disabled={verifying}
                className="text-danger hover:text-danger"
                onClick={() => {
                  onDisconnect();
                  onClose();
                }}
              >
                {t.auth.disconnect}
              </Button>
            ) : (
              <span className="font-mono text-[13px] text-muted">
                {locale === 'zh' ? '仅同源 /api/v1' : 'Same-origin /api/v1'}
              </span>
            )}
            <div className="flex items-center gap-2">
              <Button variant="secondary" disabled={verifying} onClick={onClose}>
                {locale === 'zh' ? '取消' : 'Cancel'}
              </Button>
              <Button
                type="submit"
                variant="primary"
                disabled={!keyInput.trim() || verifying}
              >
                {verifying
                  ? locale === 'zh'
                    ? '正在验证...'
                    : 'Verifying...'
                  : t.auth.connect}
              </Button>
            </div>
          </div>
        </form>
      </div>
    </div>
  );
};

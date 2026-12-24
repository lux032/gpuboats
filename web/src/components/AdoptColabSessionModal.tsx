import { useCallback, useEffect, useId, useRef, useState } from 'react';
import {
  ArrowsClockwise,
  CheckCircle,
  CircleNotch,
  Cpu,
  Globe,
  LinkSimple,
  WarningCircle,
  X,
} from '@phosphor-icons/react';
import type { ApiClient, RemoteSessionInfo } from '../lib/api';
import type { Locale } from '../lib/i18n';
import { useFocusTrap } from '../lib/useFocusTrap';
import { Badge, Button } from './ui/primitives';

interface AdoptColabSessionModalProps {
  open: boolean;
  onClose: () => void;
  client: ApiClient;
  locale: Locale;
  accountId: string;
  endpointId?: string;
  targetLabel: string;
  onAdopt: (remoteEndpointId: string) => Promise<void>;
}

export function AdoptColabSessionModal({
  open,
  onClose,
  client,
  locale,
  accountId,
  endpointId,
  targetLabel,
  onAdopt,
}: AdoptColabSessionModalProps) {
  const isZh = locale === 'zh';
  const titleId = useId();
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const reqSeqRef = useRef(0);
  const [loading, setLoading] = useState(false);
  const [adoptingId, setAdoptingId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [sessions, setSessions] = useState<RemoteSessionInfo[]>([]);

  useFocusTrap(dialogRef, open);

  const loadSessions = useCallback(async () => {
    if (!accountId) return;
    const seq = ++reqSeqRef.current;
    setLoading(true);
    setError(null);
    setSessions([]);
    try {
      const items = await client.listAccountRemoteSessions(accountId, {
        endpointId,
      });
      if (reqSeqRef.current !== seq) return;
      setSessions(items);
    } catch (err) {
      if (reqSeqRef.current !== seq) return;
      setSessions([]);
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (reqSeqRef.current === seq) {
        setLoading(false);
      }
    }
  }, [accountId, client, endpointId]);

  useEffect(() => {
    if (open) {
      void loadSessions();
    } else {
      // Invalidate any in-flight refresh when closing so stale responses never land later.
      reqSeqRef.current += 1;
      setSessions([]);
      setError(null);
      setLoading(false);
    }
    return () => {
      reqSeqRef.current += 1;
    };
  }, [open, loadSessions]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && adoptingId === null) {
        e.preventDefault();
        e.stopPropagation();
        onClose();
      }
    };
    document.addEventListener('keydown', onKeyDown, true);
    return () => document.removeEventListener('keydown', onKeyDown, true);
  }, [open, adoptingId, onClose]);

  if (!open) return null;

  const handleConfirmAdopt = async (remoteEndpointId: string) => {
    setAdoptingId(remoteEndpointId);
    setError(null);
    try {
      await onAdopt(remoteEndpointId);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setAdoptingId(null);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/55 backdrop-blur-[2px] p-4"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget && adoptingId === null) {
          onClose();
        }
      }}
      data-testid="adopt-colab-session-modal"
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        className="w-full max-w-xl rounded-2xl border border-hairline bg-surface shadow-2xl overflow-hidden animate-panel"
      >
        <div className="flex items-center justify-between gap-3 border-b border-hairline px-5 py-4">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <Globe className="h-4 w-4 text-brand shrink-0" />
              <h3 id={titleId} className="text-sm font-semibold text-ink truncate">
                {isZh ? '接管浏览器 Colab 会话 (0 次 assign)' : 'Adopt Browser Colab Session (0 assign)'}
              </h3>
            </div>
            <p className="mt-0.5 text-xs text-muted truncate">
              {isZh
                ? `账号 ${accountId} → 部署到 ${targetLabel}`
                : `Account ${accountId} → Deploy into ${targetLabel}`}
            </p>
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            <Button
              variant="secondary"
              size="sm"
              disabled={loading || adoptingId !== null}
              onClick={() => void loadSessions()}
              data-testid="adopt-refresh-btn"
            >
              <ArrowsClockwise className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
              {isZh ? '刷新列表' : 'Refresh'}
            </Button>
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg p-1.5 text-muted hover:bg-subtle hover:text-ink transition-colors cursor-pointer"
              aria-label="Close"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        <div className="p-5 space-y-3.5 max-h-[75vh] overflow-y-auto">
          <div className="rounded-xl border border-brand-border/60 bg-brand-soft/30 px-3.5 py-2.5 text-xs text-secondary space-y-1">
            <div className="font-medium text-ink">
              {isZh ? '如何绕过 CLI 30s 503 并零风控上卡？' : 'How to bypass CLI 30s 503 safely:'}
            </div>
            <p className="leading-relaxed">
              {isZh
                ? '1. 在浏览器打开 colab.research.google.com（登录同一账号）选择 GPU 并点击「连接」；2. 出现绿色对勾后点右上角「刷新列表」并选中接管；3. 端点就绪 (warm) 后可直接关闭浏览器标签页（切勿点击 Colab 菜单中的「断开连接并删除运行时」）。'
                : '1. Open colab.research.google.com on the same Google account and connect a GPU; 2. Click Refresh above and adopt the session; 3. Once warm, you can close the browser tab (do NOT click Disconnect and delete runtime).'}
            </p>
          </div>

          {error && (
            <div className="flex items-start gap-2 rounded-xl border border-danger/45 bg-danger-soft/60 px-3 py-2 text-xs text-danger">
              <WarningCircle className="h-4 w-4 shrink-0 mt-0.5" />
              <span className="break-all">{error}</span>
            </div>
          )}

          {loading ? (
            <div className="flex items-center justify-center gap-2 py-8 text-xs text-muted">
              <CircleNotch className="h-4 w-4 animate-spin text-brand" />
              {isZh ? '正在通过只读 colab sessions 扫描远端会话...' : 'Scanning active remote sessions...'}
            </div>
          ) : sessions.length === 0 ? (
            <div className="rounded-xl border border-dashed border-hairline px-4 py-7 text-center space-y-1.5">
              <p className="text-xs font-medium text-ink">
                {isZh ? '当前账号下未检测到活跃的 Colab 远端会话' : 'No active remote Colab sessions found'}
              </p>
              <p className="text-[11.5px] text-muted">
                {isZh
                  ? '请先在浏览器 Colab 页面连接好 GPU，再点上方「刷新列表」。'
                  : 'Connect a GPU in the Colab web UI first, then click Refresh above.'}
              </p>
            </div>
          ) : (
            <div className="space-y-2.5">
              {sessions.map((s) => {
                const isBound = Boolean(s.bound_endpoint_id || s.bound_job_id);
                const isIncompat = s.compatible === false;
                const canAdopt = s.adoptable && !isBound && !isIncompat;
                const isBusy = adoptingId === s.endpoint_id;
                return (
                  <div
                    key={s.endpoint_id}
                    data-testid={`adopt-session-row-${s.endpoint_id}`}
                    className={`rounded-xl border p-3.5 transition-colors ${
                      canAdopt
                        ? 'border-hairline bg-canvas hover:border-brand/60'
                        : 'border-hairline/70 bg-canvas/50 opacity-75'
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2.5">
                      <div className="min-w-0 space-y-1">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <Cpu className="h-3.5 w-3.5 text-brand shrink-0" />
                          <span className="font-mono text-xs font-semibold text-ink">
                            {s.accelerator}
                            {s.high_mem ? ' (High-RAM)' : ''}
                          </span>
                          {s.external && (
                            <Badge tone="brand" mono={false}>
                              {isZh ? '浏览器外部会话' : 'Browser Session'}
                            </Badge>
                          )}
                          {isBound && (
                            <Badge tone="warn" mono={false}>
                              {s.bound_endpoint_id
                                ? isZh
                                  ? `已被 ${s.bound_endpoint_name || s.bound_endpoint_id} 占用`
                                  : `Bound to ${s.bound_endpoint_id}`
                                : isZh
                                  ? `已被任务 ${s.bound_job_id} 占用`
                                  : `Bound to job ${s.bound_job_id}`}
                            </Badge>
                          )}
                          {!isBound && isIncompat && (
                            <Badge tone="danger" mono={false}>
                              {isZh ? '显存不兼容' : 'VRAM Incompatible'}
                            </Badge>
                          )}
                          {!isBound && !isIncompat && s.recommended_max_model_len != null && (
                            <Badge tone="ok">
                              {isZh
                                ? `适配 ctx ${s.recommended_max_model_len}`
                                : `ctx ${s.recommended_max_model_len}`}
                            </Badge>
                          )}
                        </div>
                        <div className="font-mono text-[11px] text-muted break-all">
                          {s.endpoint_id} · {s.hardware} · {s.shape}
                        </div>
                        {isIncompat && s.incompatibility_reason && (
                          <div className="text-[11px] text-danger">
                            {s.incompatibility_reason}
                          </div>
                        )}
                      </div>

                      <Button
                        variant={canAdopt ? 'primary' : 'secondary'}
                        size="sm"
                        disabled={!canAdopt || adoptingId !== null}
                        data-testid={`adopt-confirm-btn-${s.endpoint_id}`}
                        onClick={() => void handleConfirmAdopt(s.endpoint_id)}
                      >
                        {isBusy ? (
                          <CircleNotch className="h-3.5 w-3.5 animate-spin" />
                        ) : canAdopt ? (
                          <LinkSimple className="h-3.5 w-3.5" />
                        ) : (
                          <CheckCircle className="h-3.5 w-3.5" />
                        )}
                        {isBusy
                          ? isZh
                            ? '接管中...'
                            : 'Adopting...'
                          : canAdopt
                            ? isZh
                              ? '接管并部署'
                              : 'Adopt & Deploy'
                            : isZh
                              ? '不可接管'
                              : 'Unavailable'}
                      </Button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          <p className="text-[11px] text-muted leading-relaxed">
            {isZh
              ? '托管说明：接管后默认由 GPU.Boats 统一管理空闲休眠与日 CU 预算（到期自动释放防烧 CU）；如需保留浏览器卡继续跑 Notebook，停机时可点「仅解绑保留卡 (Detach)」。'
              : 'Lifecycle note: Adopted runtimes follow normal idle-sleep and CU budgets by default (releasing on sleep to prevent CU burn). Use the optional "Detach Only" button if you want to keep the browser VM alive.'}
          </p>
        </div>
      </div>
    </div>
  );
}

import {
  ArrowsClockwise,
  CaretDown,
  CaretRight,
  Copy,
  TerminalWindow,
} from '@phosphor-icons/react';
import { useCallback, useEffect, useRef, useState } from 'react';
import type { ApiClient, EndpointRuntimeLogsResponse, ModelEndpointRecord } from '../../lib/api';
import type { Locale } from '../../lib/i18n';
import { Badge } from '../ui/primitives';
import { copyToClipboard } from './endpointHelpers';

interface EndpointLiveLogsPanelProps {
  client: ApiClient;
  endpoint: ModelEndpointRecord;
  locale: Locale;
  defaultOpen?: boolean;
  onNotify?: (tone: 'ok' | 'danger', msg: string) => void;
}

function engineDisplayName(
  engine: string | null | undefined,
  capability: string,
  modelFile?: string | null
): string {
  const e = (engine || '').toLowerCase();
  if (e === 'llamacpp') return 'llama.cpp';
  if (e === 'vllm') return 'vLLM';
  if (e === 'comfyui') return 'ComfyUI';
  if (e === 'sentence-transformers' || capability === 'embedding' || capability === 'rerank') {
    return 'SentenceTransformers';
  }
  if (!e || e === 'auto') {
    if (modelFile && modelFile.toLowerCase().endsWith('.gguf')) return 'llama.cpp';
    if (capability === 'audio') return 'PyTorch Audio';
    if (capability === 'image') return 'ComfyUI';
    return 'vLLM';
  }
  return engine || 'GPU Worker';
}

export function EndpointLiveLogsPanel({
  client,
  endpoint,
  locale,
  defaultOpen = false,
  onNotify,
}: EndpointLiveLogsPanelProps) {
  const isZh = locale === 'zh';
  const isActiveTransition =
    endpoint.state === 'hunting' ||
    endpoint.state === 'warming' ||
    endpoint.state === 'error';

  const [open, setOpen] = useState(defaultOpen || isActiveTransition);
  const [logTab, setLogTab] = useState<'all' | 'control' | 'remote'>('all');
  const [logsData, setLogsData] = useState<EndpointRuntimeLogsResponse | null>(null);
  const [refreshingRemote, setRefreshingRemote] = useState(false);
  const logBoxRef = useRef<HTMLPreElement | null>(null);
  const reqSeqRef = useRef(0);
  const appliedSeqRef = useRef(0);
  const autoInFlightRef = useRef(false);
  const activeEndpointIdRef = useRef(endpoint.id);
  activeEndpointIdRef.current = endpoint.id;

  // Auto-expand when endpoint starts hunting/warming/erroring
  useEffect(() => {
    if (isActiveTransition) {
      setOpen(true);
    }
  }, [isActiveTransition, endpoint.id]);

  // Reset cached logs and invalidate in-flight requests when switching endpoints
  useEffect(() => {
    reqSeqRef.current += 1;
    appliedSeqRef.current = reqSeqRef.current;
    autoInFlightRef.current = false;
    setLogsData(null);
  }, [endpoint.id]);

  const fetchLogs = useCallback(
    async (refreshRemote = false) => {
      if (!refreshRemote && autoInFlightRef.current) {
        return;
      }
      const targetId = endpoint.id;
      const seq = ++reqSeqRef.current;
      if (refreshRemote) {
        setRefreshingRemote(true);
      } else {
        autoInFlightRef.current = true;
      }
      try {
        const res = await client.getEndpointLogs(targetId, {
          tail: 160,
          refreshRemote,
        });
        if (activeEndpointIdRef.current !== targetId || seq < appliedSeqRef.current) {
          return;
        }
        appliedSeqRef.current = seq;
        setLogsData(res);
      } catch {
        // Non-fatal: keep last snapshot visible
      } finally {
        if (refreshRemote) {
          setRefreshingRemote(false);
        } else {
          autoInFlightRef.current = false;
        }
      }
    },
    [client, endpoint.id]
  );

  useEffect(() => {
    if (!open) return;
    void fetchLogs(false);
    const intervalMs =
      endpoint.state === 'hunting' || endpoint.state === 'warming' ? 3000 : 5000;
    const timer = window.setInterval(() => {
      void fetchLogs(false);
    }, intervalMs);
    return () => {
      window.clearInterval(timer);
      reqSeqRef.current += 1;
      appliedSeqRef.current = reqSeqRef.current;
      autoInFlightRef.current = false;
    };
  }, [open, endpoint.state, fetchLogs]);

  const activeStageDetail =
    logsData?.deploy_stage_detail || endpoint.hunting_status_detail || '';
  const engineTitle = engineDisplayName(
    logsData?.engine ?? endpoint.engine,
    endpoint.capability,
    endpoint.model_file
  );
  const activeCtx = logsData?.active_max_model_len ?? null;
  const isCtxClamped =
    activeCtx != null &&
    endpoint.max_model_len != null &&
    activeCtx < endpoint.max_model_len;

  const renderedLines = (() => {
    const cp = logsData?.control_plane_logs ?? [];
    const rw = logsData?.remote_worker_logs ?? [];
    if (logTab === 'control') return cp;
    if (logTab === 'remote') return rw;
    const merged: string[] = [];
    if (cp.length > 0) {
      merged.push(
        isZh ? '=== 抢卡 / 冷启动（控制面） ===' : '=== Hunting / Bootstrap (Control Plane) ===',
        ...cp
      );
    }
    if (rw.length > 0) {
      if (merged.length > 0) merged.push('');
      merged.push(
        isZh
          ? `=== ${engineTitle} 推理服务（远端 GPU） ===`
          : `=== ${engineTitle} Worker (Remote GPU) ===`,
        ...rw
      );
    }
    return merged;
  })();

  useEffect(() => {
    if (!open || !logBoxRef.current) return;
    logBoxRef.current.scrollTop = logBoxRef.current.scrollHeight;
  }, [open, renderedLines.length, logTab]);

  return (
    <div
      data-testid={`ep-live-logs-${endpoint.id}`}
      className="rounded-xl border border-hairline bg-canvas overflow-hidden"
    >
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between gap-2 px-3.5 py-2.5 text-left hover:bg-subtle/60 transition-colors cursor-pointer"
      >
        <div className="flex flex-wrap items-center gap-2 text-xs font-semibold text-ink min-w-0">
          <TerminalWindow className="h-4 w-4 text-brand shrink-0" />
          <span>{isZh ? '实时抢卡与部署日志' : 'Live Hunting & Deploy Logs'}</span>
          <Badge tone="neutral">{engineTitle}</Badge>
          {isCtxClamped && (
            <Badge tone="brand">
              {isZh
                ? `自适应 ctx ${endpoint.max_model_len} → ${activeCtx}`
                : `clamped ctx ${endpoint.max_model_len} → ${activeCtx}`}
            </Badge>
          )}
          {logsData?.free_disk_gb != null && endpoint.state === 'warm' && (
            <span className="font-mono text-[10.5px] font-normal text-muted tabular">
              {isZh
                ? `剩 ${logsData.free_disk_gb.toFixed(1)} GiB 磁盘`
                : `${logsData.free_disk_gb.toFixed(1)} GiB free`}
            </span>
          )}
        </div>
        {open ? (
          <CaretDown className="h-3.5 w-3.5 text-muted shrink-0" />
        ) : (
          <CaretRight className="h-3.5 w-3.5 text-muted shrink-0" />
        )}
      </button>

      {open && (
        <div className="border-t border-hairline px-3 py-2.5 space-y-2">
          {activeStageDetail && (
            <div className="rounded-lg border border-hairline bg-surface px-2.5 py-1.5 text-[11.5px] text-secondary">
              <span className="font-semibold text-ink">
                {isZh ? '当前阶段：' : 'Stage: '}
              </span>
              {activeStageDetail}
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="inline-flex rounded-lg border border-hairline bg-surface p-0.5 text-[11px]">
              {(
                [
                  { id: 'all', zh: '全部', en: 'All' },
                  { id: 'control', zh: '抢卡 / 冷启', en: 'Hunt / Boot' },
                  { id: 'remote', zh: `远端 ${engineTitle}`, en: `Remote ${engineTitle}` },
                ] as const
              ).map((t) => (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => setLogTab(t.id)}
                  className={`rounded-md px-2 py-0.5 font-medium transition-colors cursor-pointer ${
                    logTab === t.id
                      ? 'bg-brand text-white'
                      : 'text-secondary hover:text-ink'
                  }`}
                >
                  {isZh ? t.zh : t.en}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-1.5">
              {endpoint.state === 'warm' && (
                <button
                  type="button"
                  disabled={refreshingRemote}
                  onClick={() => void fetchLogs(true)}
                  title={
                    isZh
                      ? '主动从远端 GPU 拉取最新推理服务日志（受 8 秒节流保护）'
                      : 'Poll remote GPU for latest inference worker logs'
                  }
                  className="inline-flex items-center gap-1 rounded-lg border border-hairline bg-surface px-2 py-1 text-[11px] font-medium text-secondary hover:border-brand hover:text-brand disabled:opacity-50 cursor-pointer"
                >
                  <ArrowsClockwise
                    className={`h-3 w-3 ${refreshingRemote ? 'animate-spin' : ''}`}
                  />
                  {isZh ? '拉取远端日志' : 'Sync GPU'}
                </button>
              )}
              <button
                type="button"
                onClick={() => {
                  const txt = renderedLines.join('\n');
                  if (!txt) return;
                  void copyToClipboard(txt).then((ok) => {
                    if (ok) {
                      onNotify?.('ok', isZh ? '日志已复制到剪贴板' : 'Logs copied.');
                    } else {
                      onNotify?.(
                        'danger',
                        isZh
                          ? '无法写入剪贴板（浏览器权限受限或非安全上下文）'
                          : 'Clipboard write failed or unavailable.'
                      );
                    }
                  });
                }}
                className="inline-flex items-center gap-1 rounded-lg border border-hairline bg-surface px-2 py-1 text-[11px] font-medium text-secondary hover:text-ink cursor-pointer"
              >
                <Copy className="h-3 w-3" />
                {isZh ? '复制' : 'Copy'}
              </button>
            </div>
          </div>

          <pre
            ref={logBoxRef}
            data-testid={`ep-live-logs-pre-${endpoint.id}`}
            className="max-h-56 overflow-y-auto rounded-lg bg-[#0d1117] px-3 py-2.5 font-mono text-[10.5px] leading-relaxed text-[#d0d7de] whitespace-pre-wrap break-all select-text"
          >
            {renderedLines.length > 0
              ? renderedLines.join('\n')
              : isZh
                ? `暂无日志。点击「抢卡启动」或「预热」后，将在此实时展示每档探测、权重下载与 ${engineTitle} 启动进度。`
                : `No logs yet. Wake or hunt a GPU to stream live tier probes, downloads, and ${engineTitle} startup logs.`}
          </pre>
        </div>
      )}
    </div>
  );
}

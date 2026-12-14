import {
  ArrowClockwise,
  Copy,
  DownloadSimple,
  MagnifyingGlass,
  Pause,
  Play,
  TerminalWindow,
  X,
} from '@phosphor-icons/react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import type { ApiClient, ArtifactRecord, JobRecord } from '../lib/api';
import {
  CANCELLABLE_JOB_STATUSES,
  copy,
  formatCleanupState,
  formatJobStatus,
  TERMINAL_JOB_STATUSES,
  type Locale,
} from '../lib/i18n';
import { RECIPES } from './QuickStartView';
import { useFocusTrap } from '../lib/useFocusTrap';
import { Pagination, TABLE_PAGE_SIZES, useClientPagination } from './ui/Pagination';
import { Badge, Button, ErrorNotice, statusToTone } from './ui/primitives';

const MAX_LOG_BUFFER_CHARS = 262_144; // 256 KB display cap

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

interface JobInspectorDrawerProps {
  job: JobRecord | null;
  sessionKey: string;
  client: ApiClient;
  locale: Locale;
  onClose: () => void;
  onReuseTemplate: (job: JobRecord) => void;
  onNotify: (tone: 'ok' | 'danger', msg: string) => void;
  onRefresh: () => Promise<void>;
}

export const JobInspectorDrawer: React.FC<JobInspectorDrawerProps> = ({
  job,
  sessionKey,
  client,
  locale,
  onClose,
  onReuseTemplate,
  onNotify,
  onRefresh,
}) => {
  const qc = useQueryClient();
  const t = copy[locale];

  const [logText, setLogText] = useState('');
  const [logTotalBytes, setLogTotalBytes] = useState(0);
  const [logTruncated, setLogTruncated] = useState(false);
  const [logLoading, setLogLoading] = useState(false);
  const [logError, setLogError] = useState<string | null>(null);
  const [logDone, setLogDone] = useState(false);
  const [logPaused, setLogPaused] = useState(false);
  const [autoScroll, setAutoScroll] = useState(true);
  const [logSearch, setLogSearch] = useState('');
  const [copiedLogs, setCopiedLogs] = useState(false);
  const [downloadingId, setDownloadingId] = useState<string | null>(null);
  const [downloadError, setDownloadError] = useState<string | null>(null);

  const offsetRef = useRef(0);
  const logPreRef = useRef<HTMLPreElement | null>(null);
  const drawerRef = useRef<HTMLDivElement | null>(null);
  const prevTerminalRef = useRef<boolean>(false);

  const jobId = job?.id ?? null;
  useFocusTrap(drawerRef, Boolean(jobId));
  const isTerminal = job ? TERMINAL_JOB_STATUSES.has(job.status) : false;

  // Reset incremental log state whenever (jobId, sessionKey) changes
  useEffect(() => {
    offsetRef.current = 0;
    setLogText('');
    setLogTotalBytes(0);
    setLogTruncated(false);
    setLogError(null);
    setLogDone(false);
    setLogPaused(false);
    setLogSearch('');
    setDownloadError(null);
    prevTerminalRef.current = isTerminal;
  }, [jobId, sessionKey]);

  // Incremental log polling (resets on job switch, caps at 256 KB, stops when terminal + EOF)
  useEffect(() => {
    if (!jobId || logPaused || logDone) return;
    let cancelled = false;
    let timer: number | null = null;

    const pullOnce = async () => {
      if (offsetRef.current === 0) setLogLoading(true);
      try {
        const res = await client.getJobLogs(jobId, offsetRef.current, 65536);
        if (cancelled) return;
        setLogError(null);
        const advanced = res.next_offset > offsetRef.current;
        if (res.content) {
          setLogText((prev) => {
            const combined = prev + res.content;
            if (combined.length > MAX_LOG_BUFFER_CHARS) {
              setLogTruncated(true);
              return combined.slice(combined.length - MAX_LOG_BUFFER_CHARS);
            }
            return combined;
          });
        }
        offsetRef.current = res.next_offset;
        setLogTotalBytes(res.next_offset);

        if (isTerminal && !advanced) {
          setLogDone(true);
          return;
        }
      } catch (err) {
        if (cancelled) return;
        setLogError(err instanceof Error ? err.message : String(err));
      } finally {
        if (!cancelled) {
          setLogLoading(false);
        }
      }
      if (!cancelled) {
        timer = window.setTimeout(() => void pullOnce(), 2000);
      }
    };

    void pullOnce();

    return () => {
      cancelled = true;
      if (timer !== null) window.clearTimeout(timer);
    };
  }, [jobId, sessionKey, client, isTerminal, logPaused, logDone]);

  // Auto-scroll log viewport when enabled
  useEffect(() => {
    if (autoScroll && logPreRef.current) {
      logPreRef.current.scrollTop = logPreRef.current.scrollHeight;
    }
  }, [logText, autoScroll]);

  // Artifacts query: low-frequency poll while active, auto-invalidate when entering terminal state
  const jobArtifactsQ = useQuery({
    queryKey: ['job-artifacts', jobId, sessionKey],
    queryFn: () => client.listJobArtifacts(jobId!),
    enabled: Boolean(jobId && sessionKey),
    refetchInterval: isTerminal ? false : 6000,
    refetchIntervalInBackground: false,
  });

  const artifactsPagination = useClientPagination(
    jobArtifactsQ.data ?? [],
    10,
    TABLE_PAGE_SIZES,
    jobId ?? ''
  );

  useEffect(() => {
    if (jobId && isTerminal && !prevTerminalRef.current) {
      prevTerminalRef.current = true;
      void qc.invalidateQueries({ queryKey: ['job-artifacts', jobId] });
    }
  }, [jobId, isTerminal, qc]);

  const filteredLogText = useMemo(() => {
    const q = logSearch.trim().toLowerCase();
    if (!q) return logText;
    return logText
      .split('\n')
      .filter((line) => line.toLowerCase().includes(q))
      .join('\n');
  }, [logText, logSearch]);

  if (!job) return null;

  const canReuseRecipe = Boolean(
    job.template_name && RECIPES.some((r) => r.template === job.template_name)
  );

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="job-inspector-title"
      className="fixed inset-0 z-50 flex justify-end bg-black/35 backdrop-blur-[2px]"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={drawerRef}
        className="w-full max-w-2xl bg-surface border-l border-hairline shadow-popover h-full flex flex-col animate-drawer-in"
      >
        {/* Header */}
        <div className="px-5 py-4 border-b border-hairline flex items-center justify-between gap-3">
          <div className="min-w-0">
            <h2
              id="job-inspector-title"
              className="font-mono text-sm font-semibold text-ink truncate"
            >
              {job.id}
            </h2>
            <div className="mt-1.5 flex flex-wrap items-center gap-2">
              <Badge tone={statusToTone(job.status)} mono={false}>
                {formatJobStatus(job.status, locale)}
              </Badge>
              <Badge tone={statusToTone(job.runtime_cleanup_state)} mono={false}>
                {formatCleanupState(job.runtime_cleanup_state, locale)}
              </Badge>
              {job.template_name && <Badge tone="neutral">{job.template_name}</Badge>}
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label={locale === 'zh' ? '关闭详情抽屉' : 'Close inspector'}
            className="rounded-md p-1.5 text-muted hover:bg-subtle hover:text-ink cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-5 space-y-5">
          {job.error_message && (
            <ErrorNotice
              title={job.error_code ?? (locale === 'zh' ? '任务异常' : 'Job Error')}
              message={job.error_message}
              copyableText={`${job.error_code ?? 'ERROR'}: ${job.error_message}`}
            />
          )}

          {/* Incremental Log Terminal + Toolbar */}
          <div className="space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-sm font-medium text-secondary">
                <TerminalWindow className="h-3.5 w-3.5 text-muted" />
                <span>{locale === 'zh' ? '脱敏执行日志' : 'Sanitized Execution Logs'}</span>
                {logDone && (
                  <span className="font-mono text-xs text-muted tabular">
                    ·{' '}
                    {locale === 'zh'
                      ? `已结束 (${formatBytes(logTotalBytes)})`
                      : `EOF (${formatBytes(logTotalBytes)})`}
                  </span>
                )}
              </div>

              <div className="flex items-center gap-1.5">
                <div className="relative">
                  <MagnifyingGlass className="pointer-events-none absolute left-2 top-1/2 h-3 w-3 -translate-y-1/2 text-muted" />
                  <input
                    value={logSearch}
                    onChange={(e) => setLogSearch(e.target.value)}
                    placeholder={locale === 'zh' ? '筛选日志...' : 'Filter logs...'}
                    aria-label={locale === 'zh' ? '筛选日志' : 'Filter logs'}
                    className="h-8 w-36 sm:w-44 rounded-lg border border-hairline bg-canvas pl-6 pr-2 font-mono text-[13px] text-ink focus:border-brand focus:outline-none"
                  />
                </div>
                {!logDone && (
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => setLogPaused((p) => !p)}
                    title={logPaused ? 'Resume' : 'Pause'}
                  >
                    {logPaused ? (
                      <Play className="h-3 w-3" />
                    ) : (
                      <Pause className="h-3 w-3" />
                    )}
                  </Button>
                )}
                <Button
                  variant={autoScroll ? 'secondary' : 'ghost'}
                  size="sm"
                  onClick={() => setAutoScroll((s) => !s)}
                >
                  {locale === 'zh' ? (autoScroll ? '自动滚动' : '已停滚动') : autoScroll ? 'Follow' : 'Static'}
                </Button>
                <Button
                  variant="secondary"
                  size="sm"
                  disabled={!logText}
                  onClick={() => {
                    void navigator.clipboard?.writeText(logText);
                    setCopiedLogs(true);
                    window.setTimeout(() => setCopiedLogs(false), 1800);
                  }}
                >
                  <Copy className="h-3 w-3" />
                  {copiedLogs ? (locale === 'zh' ? '已复制' : 'Copied') : locale === 'zh' ? '复制' : 'Copy'}
                </Button>
              </div>
            </div>

            {logTruncated && (
              <p className="text-[13px] text-warn">
                {locale === 'zh'
                  ? '更早日志已折叠（界面仅保留最近 256 KB 以保证流畅）。'
                  : 'Earlier log output trimmed (showing latest 256 KB).'}
              </p>
            )}

            {logError && (
              <ErrorNotice
                title={locale === 'zh' ? '日志读取失败' : 'Failed to load logs'}
                message={logError}
                action={
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => {
                      setLogError(null);
                      setLogDone(false);
                      setLogPaused(false);
                    }}
                  >
                    {locale === 'zh' ? '重试' : 'Retry'}
                  </Button>
                }
              />
            )}

            <pre
              ref={logPreRef}
              className="h-64 overflow-auto rounded-md border border-hairline bg-canvas p-3.5 font-mono text-[13px] leading-relaxed text-ink whitespace-pre-wrap break-words"
            >
              {logLoading && !logText
                ? locale === 'zh'
                  ? '正在读取日志...'
                  : 'Loading logs...'
                : filteredLogText ||
                  (logSearch.trim()
                    ? locale === 'zh'
                      ? '无匹配日志行。'
                      : 'No matching log lines.'
                    : locale === 'zh'
                      ? '暂无日志输出...'
                      : 'No log output yet...')}
            </pre>
          </div>

          {/* Artifacts */}
          <div className="space-y-2">
            <div className="flex items-center justify-between gap-2">
              <div className="text-sm font-medium text-secondary">
                {locale === 'zh'
                  ? '任务产物（下载时执行 SHA-256 校验）'
                  : 'Artifacts (SHA-256 verified on download)'}
              </div>
              <Button
                variant="ghost"
                size="sm"
                onClick={() =>
                  void qc.invalidateQueries({ queryKey: ['job-artifacts', job.id] })
                }
              >
                <ArrowClockwise className="h-3.5 w-3.5" />
                {t.actions.refresh}
              </Button>
            </div>

            {downloadError && (
              <ErrorNotice
                title={locale === 'zh' ? '产物下载失败' : 'Artifact Download Failed'}
                message={downloadError}
                onDismiss={() => setDownloadError(null)}
              />
            )}

            {jobArtifactsQ.isLoading ? (
              <div className="space-y-2">
                <div className="h-11 rounded-md bg-subtle animate-pulse" />
                <div className="h-11 rounded-md bg-subtle animate-pulse" />
              </div>
            ) : jobArtifactsQ.isError ? (
              <ErrorNotice
                title={locale === 'zh' ? '产物列表读取失败' : 'Failed to load artifacts'}
                message={
                  jobArtifactsQ.error instanceof Error
                    ? jobArtifactsQ.error.message
                    : String(jobArtifactsQ.error)
                }
                action={
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => void jobArtifactsQ.refetch()}
                  >
                    {locale === 'zh' ? '重试' : 'Retry'}
                  </Button>
                }
              />
            ) : (jobArtifactsQ.data ?? []).length === 0 ? (
              <p className="rounded-md border border-dashed border-hairline bg-canvas px-3.5 py-4 text-sm text-muted text-center">
                {isTerminal
                  ? locale === 'zh'
                    ? '该任务未生成可下载产物。'
                    : 'No artifacts were produced by this job.'
                  : locale === 'zh'
                    ? '任务尚未结束，完成后将自动刷新产物列表。'
                    : 'Job in progress — artifacts will refresh automatically on completion.'}
              </p>
            ) : (
              <div className="overflow-hidden rounded-md border border-hairline bg-canvas">
                <div className="divide-y divide-hairline">
                  {(artifactsPagination.pageItems as ArtifactRecord[]).map((art) => (
                    <div
                      key={art.id}
                      className="px-3.5 py-2.5 flex items-center justify-between gap-3 text-sm"
                    >
                      <div className="min-w-0">
                        <div
                          className="font-mono font-medium text-ink truncate"
                          title={art.filename}
                        >
                          {art.filename}
                        </div>
                        <div className="font-mono text-xs text-muted tabular">
                          {art.direction} · {formatBytes(art.size_bytes)} · sha256:
                          {art.sha256.slice(0, 12)}
                        </div>
                      </div>
                      <Button
                        variant="secondary"
                        size="sm"
                        disabled={downloadingId === art.id}
                        onClick={async () => {
                          setDownloadingId(art.id);
                          setDownloadError(null);
                          try {
                            await client.downloadArtifact(art.id, art.filename);
                          } catch (err) {
                            setDownloadError(
                              err instanceof Error ? err.message : String(err)
                            );
                          } finally {
                            setDownloadingId(null);
                          }
                        }}
                      >
                        <DownloadSimple className="h-3.5 w-3.5" />
                        {downloadingId === art.id
                          ? locale === 'zh'
                            ? '下载中...'
                            : 'Downloading...'
                          : t.actions.download}
                      </Button>
                    </div>
                  ))}
                </div>
                <Pagination
                  page={artifactsPagination.page}
                  pageSize={artifactsPagination.pageSize}
                  totalItems={artifactsPagination.totalItems}
                  onPageChange={artifactsPagination.setPage}
                  onPageSizeChange={artifactsPagination.setPageSize}
                  pageSizeOptions={artifactsPagination.pageSizeOptions}
                  locale={locale}
                  variant="footer"
                  compact
                  testId="pagination-artifacts"
                />
              </div>
            )}
          </div>
        </div>

        {/* Footer Actions: Safe Template Reuse + Bounded Cancel */}
        <div className="px-5 py-3.5 border-t border-hairline flex flex-wrap items-center justify-between gap-2">
          <div>
            {canReuseRecipe && (
              <Button variant="secondary" onClick={() => onReuseTemplate(job)}>
                <Copy className="h-3.5 w-3.5" />
                {locale === 'zh' ? '复制配置创建新任务' : 'Duplicate to Quick Start'}
              </Button>
            )}
          </div>
          <div className="flex items-center gap-2">
            {CANCELLABLE_JOB_STATUSES.has(job.status) && (
              <Button
                variant="danger"
                onClick={async () => {
                  try {
                    await client.cancelJob(job.id);
                    onNotify(
                      'ok',
                      locale === 'zh' ? '已发送取消请求' : 'Cancel requested'
                    );
                    await onRefresh();
                  } catch (err) {
                    onNotify('danger', err instanceof Error ? err.message : String(err));
                  }
                }}
              >
                {t.actions.cancel}
              </Button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

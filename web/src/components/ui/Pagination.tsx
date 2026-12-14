import { CaretDown, CaretLeft, CaretRight } from '@phosphor-icons/react';
import React, { useEffect, useMemo, useState } from 'react';
import type { Locale } from '../../lib/i18n';

export const LEDGER_PAGE_SIZES = [6, 12, 24] as const;
export const GRID_PAGE_SIZES = [12, 24, 48] as const;
export const TABLE_PAGE_SIZES = [10, 20, 50] as const;

export interface PaginationProps {
  page: number;
  pageSize: number;
  totalItems: number;
  onPageChange: (nextPage: number) => void;
  onPageSizeChange?: (nextSize: number) => void;
  pageSizeOptions?: readonly number[];
  locale: Locale;
  variant?: 'standalone' | 'footer' | 'inline';
  compact?: boolean;
  testId?: string;
  scrollTargetRef?: React.RefObject<HTMLElement | null>;
}

/** Build compact page token sequence like [1, '…', 4, 5, 6, '…', 12]. */
function buildPageTokens(current: number, totalPages: number): Array<number | 'ellipsis'> {
  if (totalPages <= 7) {
    return Array.from({ length: totalPages }, (_, i) => i + 1);
  }
  const tokens: Array<number | 'ellipsis'> = [1];
  const left = Math.max(2, current - 1);
  const right = Math.min(totalPages - 1, current + 1);

  if (left > 2) tokens.push('ellipsis');
  for (let p = left; p <= right; p += 1) {
    tokens.push(p);
  }
  if (right < totalPages - 1) tokens.push('ellipsis');
  tokens.push(totalPages);
  return tokens;
}

export const Pagination: React.FC<PaginationProps> = ({
  page,
  pageSize,
  totalItems,
  onPageChange,
  onPageSizeChange,
  pageSizeOptions,
  locale,
  variant = 'footer',
  compact = false,
  testId,
  scrollTargetRef,
}) => {
  if (totalItems <= 0) return null;

  const totalPages = Math.max(1, Math.ceil(totalItems / pageSize));
  const safePage = Math.min(Math.max(1, page), totalPages);
  const startIdx = (safePage - 1) * pageSize + 1;
  const endIdx = Math.min(totalItems, safePage * pageSize);
  const tokens = buildPageTokens(safePage, totalPages);

  const goTo = (next: number) => {
    const clamped = Math.min(Math.max(1, next), totalPages);
    if (clamped === safePage) return;
    onPageChange(clamped);
    if (scrollTargetRef?.current) {
      scrollTargetRef.current.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  };

  const containerCls =
    variant === 'inline'
      ? ''
      : variant === 'standalone'
        ? `rounded-2xl border border-hairline bg-surface shadow-stage ${compact ? 'px-3.5 py-2.5' : 'px-4 py-3'}`
        : `border-t border-hairline bg-canvas/40 ${compact ? 'px-4 py-2.5' : 'px-5 py-3'}`;

  return (
    <nav
      aria-label={locale === 'zh' ? '分页导航' : 'Pagination'}
      data-testid={testId}
      className={`flex flex-wrap items-center justify-between gap-2.5 text-xs ${containerCls}`}
    >
      <div className="flex items-center gap-2 font-mono text-[11px] text-muted tabular">
        <span>
          {locale === 'zh'
            ? `显示 ${startIdx}–${endIdx} / 共 ${totalItems} 条`
            : `Showing ${startIdx}–${endIdx} of ${totalItems}`}
        </span>
        {totalPages > 1 && (
          <span className="hidden sm:inline text-muted/75">
            · {locale === 'zh' ? `第 ${safePage}/${totalPages} 页` : `Page ${safePage}/${totalPages}`}
          </span>
        )}
      </div>

      <div className="flex flex-wrap items-center gap-2">
        {onPageSizeChange && pageSizeOptions && pageSizeOptions.length > 0 && (
          <div className="relative">
            <select
              value={pageSize}
              onChange={(e) => {
                const nextSize = Number(e.target.value);
                if (Number.isFinite(nextSize) && nextSize > 0) {
                  onPageSizeChange(nextSize);
                }
              }}
              aria-label={locale === 'zh' ? '每页显示条数' : 'Items per page'}
              className="h-7 appearance-none rounded-lg border border-hairline bg-surface pl-2.5 pr-6 font-mono text-[11px] text-secondary focus:border-brand focus:outline-none cursor-pointer"
            >
              {pageSizeOptions.map((opt) => (
                <option key={opt} value={opt}>
                  {locale === 'zh' ? `${opt} 条/页` : `${opt} / page`}
                </option>
              ))}
            </select>
            <CaretDown className="pointer-events-none absolute right-1.5 top-1/2 h-3 w-3 -translate-y-1/2 text-muted" />
          </div>
        )}

        <div className="inline-flex items-center gap-1">
          <button
            type="button"
            disabled={safePage <= 1}
            onClick={() => goTo(safePage - 1)}
            aria-label={locale === 'zh' ? '上一页' : 'Previous page'}
            className="inline-flex h-7 min-w-7 items-center justify-center rounded-lg border border-transparent bg-transparent px-1.5 text-muted transition-colors hover:bg-subtle hover:text-ink disabled:opacity-35 disabled:pointer-events-none cursor-pointer"
          >
            <CaretLeft className="h-3.5 w-3.5" />
          </button>

          {tokens.map((tok, idx) =>
            tok === 'ellipsis' ? (
              <span
                key={`ellipsis-${idx}`}
                className="inline-flex h-7 min-w-6 items-center justify-center font-mono text-[11px] text-muted select-none"
              >
                …
              </span>
            ) : (
              <button
                key={tok}
                type="button"
                onClick={() => goTo(tok)}
                aria-current={tok === safePage ? 'page' : undefined}
                className={`inline-flex h-7 min-w-7 items-center justify-center rounded-lg border px-2 font-mono text-[11px] tabular transition-colors cursor-pointer ${
                  tok === safePage
                    ? 'border-brand-border bg-brand-soft text-brand font-semibold'
                    : 'border-transparent bg-transparent text-muted hover:bg-subtle hover:text-ink'
                }`}
              >
                {tok}
              </button>
            )
          )}

          <button
            type="button"
            disabled={safePage >= totalPages}
            onClick={() => goTo(safePage + 1)}
            aria-label={locale === 'zh' ? '下一页' : 'Next page'}
            className="inline-flex h-7 min-w-7 items-center justify-center rounded-lg border border-transparent bg-transparent px-1.5 text-muted transition-colors hover:bg-subtle hover:text-ink disabled:opacity-35 disabled:pointer-events-none cursor-pointer"
          >
            <CaretRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    </nav>
  );
};

export interface ClientPaginationState<T> {
  page: number;
  setPage: (next: number) => void;
  pageSize: number;
  setPageSize: (next: number) => void;
  totalItems: number;
  totalPages: number;
  pageItems: T[];
  pageSizeOptions: readonly number[];
}

export function useClientPagination<T>(
  items: readonly T[],
  defaultPageSize: number,
  pageSizeOptions: readonly number[] = TABLE_PAGE_SIZES,
  resetKey?: string | number
): ClientPaginationState<T> {
  const [page, setPage] = useState(1);
  const [pageSize, setPageSizeState] = useState(defaultPageSize);

  useEffect(() => {
    setPage(1);
  }, [resetKey]);

  const totalItems = items.length;
  const totalPages = Math.max(1, Math.ceil(totalItems / pageSize));
  const safePage = Math.min(Math.max(1, page), totalPages);

  const pageItems = useMemo(() => {
    const start = (safePage - 1) * pageSize;
    return items.slice(start, start + pageSize);
  }, [items, safePage, pageSize]);

  const setPageSize = (next: number) => {
    setPageSizeState(next);
    setPage(1);
  };

  return {
    page: safePage,
    setPage,
    pageSize,
    setPageSize,
    totalItems,
    totalPages,
    pageItems,
    pageSizeOptions,
  };
}

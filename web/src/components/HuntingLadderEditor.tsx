import { ArrowDown, ArrowUp, Plus, ShieldCheck, X } from '@phosphor-icons/react';
import type { AcceleratorPreflightItem, AcceleratorTierSpec } from '../lib/api';
import type { Locale } from '../lib/i18n';

export interface HuntingStrategyTemplate {
  id: string;
  zh: string;
  en: string;
  tiers: AcceleratorTierSpec[];
}

export const HUNTING_STRATEGY_TEMPLATES: readonly HuntingStrategyTemplate[] = [
  {
    id: 'h3-heavy',
    zh: 'H3 / 大模型大卡',
    en: 'H3 / Heavy GPU',
    tiers: [
      { accelerator: 'G4', high_mem: true },
      { accelerator: 'H100', high_mem: true },
      { accelerator: 'A100', high_mem: false },
      { accelerator: 'A100', high_mem: true },
      { accelerator: 'L4', high_mem: true },
    ],
  },
  {
    id: 'budget-image',
    zh: '日常省钱画图',
    en: 'Budget Image',
    tiers: [
      { accelerator: 'L4', high_mem: false },
      { accelerator: 'T4', high_mem: false },
    ],
  },
  {
    id: 'balanced',
    zh: '均衡抢卡',
    en: 'Balanced',
    tiers: [
      { accelerator: 'A100', high_mem: false },
      { accelerator: 'L4', high_mem: false },
      { accelerator: 'T4', high_mem: false },
    ],
  },
];

export const ENDPOINT_HUNTING_TEMPLATES: readonly HuntingStrategyTemplate[] = [
  {
    id: 'ep-lightweight',
    zh: '轻量省钱 (L4 → T4)',
    en: 'Budget (L4 → T4)',
    tiers: [
      { accelerator: 'L4', high_mem: false },
      { accelerator: 'T4', high_mem: false },
    ],
  },
  {
    id: 'ep-balanced-large',
    zh: '中大卡均衡 (A100 → L4)',
    en: 'Balanced (A100 → L4)',
    tiers: [
      { accelerator: 'A100', high_mem: false },
      { accelerator: 'A100', high_mem: true },
      { accelerator: 'L4', high_mem: false },
    ],
  },
  {
    id: 'ep-flagship',
    zh: '旗舰大卡抢占 (G4 → H100 → A100)',
    en: 'Flagship (G4 → H100 → A100)',
    tiers: [
      { accelerator: 'G4', high_mem: true },
      { accelerator: 'H100', high_mem: true },
      { accelerator: 'A100', high_mem: false },
      { accelerator: 'A100', high_mem: true },
    ],
  },
];

interface HuntingLadderEditorProps {
  locale: Locale;
  availableAccelerators: string[];
  supportsHighMem: boolean;
  tiers: AcceleratorTierSpec[];
  onChangeTiers: (next: AcceleratorTierSpec[]) => void;
  huntEnabled: boolean;
  onChangeHuntEnabled: (enabled: boolean) => void;
  huntMaxSeconds: number;
  onChangeHuntMaxSeconds: (seconds: number) => void;
  interTierCooldownSeconds?: number;
  onChangeInterTierCooldownSeconds?: (seconds: number) => void;
  roundBackoffSeconds?: number[];
  onChangeRoundBackoffSeconds?: (values: number[]) => void;
  disabled?: boolean;
  readOnlyNotice?: string;
  activeAccelerator?: string | null;
  templates?: readonly HuntingStrategyTemplate[];
  tierCompatibilityMap?: Record<string, AcceleratorPreflightItem>;
}

const BACKOFF_PRESETS: ReadonlyArray<{ labelZh: string; labelEn: string; values: number[] }> = [
  { labelZh: '保号推荐 (90/180/300/600s)', labelEn: 'Safe Rec (90/180/300/600s)', values: [90, 180, 300, 600] },
  { labelZh: '标准 (60/120/180s)', labelEn: 'Standard (60/120/180s)', values: [60, 120, 180] },
  { labelZh: '温和 (120/240/480s)', labelEn: 'Gentle (120/240/480s)', values: [120, 240, 480] },
  { labelZh: '极保守 (180/300/600s)', labelEn: 'Ultra-Safe (180/300/600s)', values: [180, 300, 600] },
];

export function HuntingLadderEditor({
  locale,
  availableAccelerators,
  supportsHighMem,
  tiers,
  onChangeTiers,
  huntEnabled,
  onChangeHuntEnabled,
  huntMaxSeconds,
  onChangeHuntMaxSeconds,
  interTierCooldownSeconds = 15,
  onChangeInterTierCooldownSeconds,
  roundBackoffSeconds = [90, 180, 300, 600],
  onChangeRoundBackoffSeconds,
  disabled = false,
  readOnlyNotice,
  activeAccelerator,
  templates = HUNTING_STRATEGY_TEMPLATES,
  tierCompatibilityMap,
}: HuntingLadderEditorProps) {
  const isZh = locale === 'zh';
  const addableGpus = Array.from(
    new Set(
      availableAccelerators
        .map((a) => a.toUpperCase())
        .filter((a) => a !== 'CPU')
    )
  );

  const matchTemplateTiers = (tpl: HuntingStrategyTemplate): AcceleratorTierSpec[] =>
    tpl.tiers
      .filter((t) => {
        const acc = t.accelerator.toUpperCase();
        if (!addableGpus.includes(acc)) return false;
        const compat = tierCompatibilityMap?.[acc];
        if (compat && compat.status === 'incompatible') return false;
        return true;
      })
      .map((t) => ({
        accelerator: t.accelerator.toUpperCase(),
        high_mem: supportsHighMem && t.accelerator.toUpperCase() !== 'CPU' ? t.high_mem : false,
      }));

  const applyTemplate = (tpl: HuntingStrategyTemplate) => {
    if (disabled) return;
    const filtered = matchTemplateTiers(tpl);
    if (filtered.length === 0) return;
    onChangeTiers(filtered);
    onChangeHuntEnabled(true);
  };

  const moveTier = (idx: number, delta: -1 | 1) => {
    if (disabled) return;
    const target = idx + delta;
    if (target < 0 || target >= tiers.length) return;
    const next = [...tiers];
    const [moved] = next.splice(idx, 1);
    next.splice(target, 0, moved);
    onChangeTiers(next);
  };

  const toggleHighMem = (idx: number) => {
    if (disabled || !supportsHighMem) return;
    onChangeTiers(
      tiers.map((item, i) =>
        i === idx && item.accelerator.toUpperCase() !== 'CPU'
          ? { ...item, high_mem: !item.high_mem }
          : item
      )
    );
  };

  const removeTier = (idx: number) => {
    if (disabled) return;
    onChangeTiers(tiers.filter((_, i) => i !== idx));
  };

  const addTier = (gpu: string, highMemOverride?: boolean) => {
    if (disabled || tiers.length >= 8) return;
    const acc = gpu.toUpperCase();
    const defaultHm =
      highMemOverride !== undefined
        ? supportsHighMem && acc !== 'CPU' && highMemOverride
        : supportsHighMem && acc !== 'CPU' && ['G4', 'H100'].includes(acc);
    onChangeTiers([...tiers, { accelerator: acc, high_mem: defaultHm }]);
  };

  return (
    <div className="rounded-xl border border-hairline bg-canvas/80 p-3 space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 text-xs font-semibold text-ink">
          <ShieldCheck className="h-3.5 w-3.5 text-brand" />
          <span>{isZh ? '显卡抢卡顺序 & 后台蹲卡' : 'GPU Hunting Order & Preemption'}</span>
        </div>
        <label className="inline-flex items-center gap-1.5 text-xs text-secondary cursor-pointer">
          <input
            type="checkbox"
            disabled={disabled}
            checked={huntEnabled}
            onChange={(e) => onChangeHuntEnabled(e.target.checked)}
            className="rounded border-hairline accent-brand"
          />
          {isZh ? '缺卡自动蹲卡 (0 CU)' : 'Background Hunting (0 CU)'}
        </label>
      </div>

      {disabled && readOnlyNotice && (
        <div className="rounded-lg border border-warn/40 bg-warn/10 px-2.5 py-1.5 text-[11px] text-warn">
          {readOnlyNotice}
        </div>
      )}

      {/* Strategy Preset Templates */}
      {!disabled && (
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-[11px] text-muted">{isZh ? '快捷策略：' : 'Presets:'}</span>
          {templates.map((tpl) => {
            const matchedCount = matchTemplateTiers(tpl).length;
            return (
              <button
                key={tpl.id}
                type="button"
                disabled={matchedCount === 0}
                onClick={() => applyTemplate(tpl)}
                title={
                  matchedCount === 0
                    ? isZh
                      ? '当前算力平台或所选模型显存无匹配该策略的 GPU 档位'
                      : 'No compatible GPU tiers for this provider/model'
                    : undefined
                }
                className="rounded-lg border border-brand-border/70 bg-brand-soft/45 px-2 py-0.5 text-[11px] font-medium text-brand hover:bg-brand-soft disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer transition-colors"
              >
                {isZh ? tpl.zh : tpl.en}
              </button>
            );
          })}
        </div>
      )}

      {/* Ordered Tier List */}
      {tiers.length === 0 ? (
        <div className="rounded-lg border border-dashed border-hairline px-3 py-2 text-[11px] text-muted">
          {isZh
            ? '未设置多档回退链（将仅尝试首选 GPU）。点击下方按钮按优先级添加显卡档位。'
            : 'No fallback ladder configured (will only try primary GPU). Add tiers below in priority order.'}
        </div>
      ) : (
        <div className="space-y-1.5">
          {tiers.map((tier, idx) => {
            const accUpper = tier.accelerator.toUpperCase();
            const isCpu = accUpper === 'CPU';
            const isHit =
              Boolean(activeAccelerator) &&
              activeAccelerator?.toUpperCase() === accUpper;
            const compat = tierCompatibilityMap?.[accUpper];
            const isIncompatible = compat?.status === 'incompatible';
            const isRisky = compat?.status === 'risky';
            const isClamped = compat?.primary_issue_code === 'CONTEXT_ADAPTIVE_CLAMP';
            return (
              <div
                key={`${tier.accelerator}-${idx}`}
                className={`flex items-center justify-between gap-2 rounded-lg border px-2.5 py-1.5 ${
                  isIncompatible
                    ? 'border-danger/55 bg-danger-soft/45'
                    : isHit
                      ? 'border-ok/50 bg-ok/10'
                      : isRisky
                        ? 'border-warn/45 bg-warn-soft/30'
                        : 'border-hairline bg-surface'
                }`}
              >
                <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                  <span className="font-mono text-[11px] font-semibold text-muted w-5">
                    #{idx + 1}
                  </span>
                  <span className="font-mono text-xs font-semibold text-ink">
                    {tier.accelerator}
                  </span>
                  {supportsHighMem && !isCpu && (
                    <button
                      type="button"
                      disabled={disabled}
                      onClick={() => toggleHighMem(idx)}
                      title={
                        isZh
                          ? '点击切换标准内存 / High-RAM（Colab --high-mem）'
                          : 'Click to toggle Standard / High-RAM (--high-mem)'
                      }
                      className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-medium transition-colors ${
                        disabled ? 'cursor-default opacity-75' : 'cursor-pointer'
                      } ${
                        tier.high_mem
                          ? 'bg-brand text-white'
                          : 'border border-hairline bg-subtle text-secondary hover:border-brand hover:text-brand'
                      }`}
                    >
                      {tier.high_mem ? 'High-RAM' : isZh ? '标准内存' : 'Standard'}
                    </button>
                  )}
                  {compat && (
                    <span
                      title={compat.primary_issue_message ?? undefined}
                      className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-medium ${
                        isIncompatible
                          ? 'bg-danger/15 text-danger'
                          : isRisky
                            ? 'bg-warn/15 text-warn'
                            : isClamped
                              ? 'bg-brand-soft text-brand'
                              : 'bg-ok/15 text-ok'
                      }`}
                    >
                      {isIncompatible
                        ? compat.primary_issue_code === 'OOM'
                          ? isZh
                            ? `显存不足 (${compat.usable_vram_gb.toFixed(0)}G)`
                            : `OOM (${compat.usable_vram_gb.toFixed(0)}G)`
                          : compat.primary_issue_code || (isZh ? '不兼容' : 'Blocked')
                        : isClamped && compat.recommended_max_model_len
                          ? isZh
                            ? `自适应 ctx ${compat.recommended_max_model_len}`
                            : `clamp ctx ${compat.recommended_max_model_len}`
                          : compat.headroom_gb != null
                            ? isZh
                              ? `余量 +${compat.headroom_gb.toFixed(1)}G`
                              : `+${compat.headroom_gb.toFixed(1)}G free`
                            : isZh
                              ? '兼容'
                              : 'Fits'}
                    </span>
                  )}
                  {compat?.cu_per_hour != null && (
                    <span className="font-mono text-[10px] text-muted tabular">
                      {compat.cu_per_hour.toFixed(2)} CU/h
                    </span>
                  )}
                  {isHit && (
                    <span className="rounded bg-ok/20 px-1.5 py-0.5 text-[10px] font-semibold text-ok">
                      {isZh ? '当前命中' : 'Active'}
                    </span>
                  )}
                </div>

                {!disabled && (
                  <div className="flex items-center gap-1 shrink-0">
                    <button
                      type="button"
                      disabled={idx === 0}
                      onClick={() => moveTier(idx, -1)}
                      aria-label={isZh ? '上移优先级' : 'Move up'}
                      className="rounded p-1 text-muted hover:bg-subtle hover:text-ink disabled:opacity-30 cursor-pointer"
                    >
                      <ArrowUp className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      disabled={idx === tiers.length - 1}
                      onClick={() => moveTier(idx, 1)}
                      aria-label={isZh ? '下移优先级' : 'Move down'}
                      className="rounded p-1 text-muted hover:bg-subtle hover:text-ink disabled:opacity-30 cursor-pointer"
                    >
                      <ArrowDown className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={() => removeTier(idx)}
                      aria-label={isZh ? '移除此档位' : 'Remove tier'}
                      className={`rounded p-1 hover:bg-subtle cursor-pointer ${
                        isIncompatible ? 'text-danger font-semibold' : 'text-muted hover:text-danger'
                      }`}
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}

      {/* Add GPU buttons */}
      {!disabled && (
        <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
          {addableGpus.length === 0 ? (
            <span className="text-[11px] text-warn">
              {isZh
                ? '当前算力平台未声明可用的 GPU 档位，请切换支持 GPU 的算力账号。'
                : 'No GPU accelerators advertised for this provider; pick a GPU-capable account.'}
            </span>
          ) : (
            <>
              <span className="text-[11px] text-muted">
                {isZh ? '添加档位（最多 8 档）：' : 'Add tier (max 8):'}
              </span>
              {addableGpus.map((gpu) => {
                const compat = tierCompatibilityMap?.[gpu];
                const isBlocked = compat?.status === 'incompatible';
                const compatHint = compat?.primary_issue_message ?? undefined;
                return gpu === 'A100' && supportsHighMem ? (
                  <span key={gpu} className="inline-flex items-center gap-1.5">
                    <button
                      type="button"
                      disabled={tiers.length >= 8}
                      onClick={() => addTier('A100', false)}
                      title={
                        compatHint ||
                        (isZh
                          ? '添加标准 A100（不带 --high-mem，Colab 标准 A100 已有 83.5GB 内存）'
                          : 'Add standard A100 (without --high-mem)')
                      }
                      className={`inline-flex items-center gap-0.5 rounded-lg border border-dashed px-2 py-0.5 font-mono text-[11px] disabled:opacity-40 cursor-pointer ${
                        isBlocked
                          ? 'border-danger/45 bg-danger-soft/25 text-danger/80 hover:border-danger'
                          : 'border-hairline bg-surface text-secondary hover:border-brand hover:text-brand'
                      }`}
                    >
                      <Plus className="h-3 w-3" />
                      {isZh ? 'A100 标准' : 'A100 Std'}
                    </button>
                    <button
                      type="button"
                      disabled={tiers.length >= 8}
                      onClick={() => addTier('A100', true)}
                      title={
                        compatHint ||
                        (isZh
                          ? '添加高内存 A100（带 --high-mem）'
                          : 'Add High-RAM A100 (with --high-mem)')
                      }
                      className={`inline-flex items-center gap-0.5 rounded-lg border border-dashed px-2 py-0.5 font-mono text-[11px] disabled:opacity-40 cursor-pointer ${
                        isBlocked
                          ? 'border-danger/45 bg-danger-soft/25 text-danger/80 hover:border-danger'
                          : 'border-hairline bg-surface text-secondary hover:border-brand hover:text-brand'
                      }`}
                    >
                      <Plus className="h-3 w-3" />
                      A100 High-RAM
                    </button>
                  </span>
                ) : (
                  <button
                    key={gpu}
                    type="button"
                    disabled={tiers.length >= 8}
                    onClick={() => addTier(gpu)}
                    title={compatHint}
                    className={`inline-flex items-center gap-0.5 rounded-lg border border-dashed px-2 py-0.5 font-mono text-[11px] disabled:opacity-40 cursor-pointer ${
                      isBlocked
                        ? 'border-danger/45 bg-danger-soft/25 text-danger/80 hover:border-danger'
                        : 'border-hairline bg-surface text-secondary hover:border-brand hover:text-brand'
                    }`}
                  >
                    <Plus className="h-3 w-3" />
                    {gpu}
                    {isBlocked ? (isZh ? ' (不兼容)' : ' (OOM)') : ''}
                  </button>
                );
              })}
            </>
          )}
        </div>
      )}

      {/* Hunting Backoff & Max Duration */}
      {huntEnabled && (
        <div className="space-y-2.5 pt-2 border-t border-hairline/70 text-[11px] text-muted">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            <label className="flex items-center justify-between gap-2">
              <span>{isZh ? '最长蹲卡（秒）' : 'Max Hunt (s)'}</span>
              <input
                type="number"
                disabled={disabled}
                min={60}
                max={14400}
                step={60}
                value={huntMaxSeconds}
                onChange={(e) =>
                  onChangeHuntMaxSeconds(
                    Math.max(60, Math.min(14400, Number(e.target.value) || 1800))
                  )
                }
                className="h-7 w-24 rounded-lg border border-hairline bg-surface px-2 font-mono text-xs text-ink disabled:opacity-60"
              />
            </label>
            <label className="flex items-center justify-between gap-2">
              <span
                title={
                  isZh
                    ? '同一轮内从高档卡切换到下一档卡的防封冷却时间（10~120秒）'
                    : 'Anti-abuse cooldown between consecutive tiers in one round (10-120s)'
                }
              >
                {isZh ? '切档间隔（秒）' : 'Tier Gap (s)'}
              </span>
              <input
                type="number"
                disabled={disabled || !onChangeInterTierCooldownSeconds}
                min={10}
                max={120}
                step={1}
                value={interTierCooldownSeconds}
                onChange={(e) =>
                  onChangeInterTierCooldownSeconds?.(
                    Math.max(10, Math.min(120, Math.round(Number(e.target.value) || 15)))
                  )
                }
                className="h-7 w-20 rounded-lg border border-hairline bg-surface px-2 font-mono text-xs text-ink disabled:opacity-60"
              />
            </label>
          </div>

          {onChangeRoundBackoffSeconds ? (
            <div className="space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-1.5">
                <span>
                  {isZh
                    ? '整轮无卡退避（秒 · 自动叠加 ±20% 随机抖动）'
                    : 'Round Backoff (s · auto ±20% jitter)'}
                </span>
                <div className="flex flex-wrap items-center gap-1">
                  {BACKOFF_PRESETS.map((p) => {
                    const active =
                      p.values.length === roundBackoffSeconds.length &&
                      p.values.every((v, i) => v === roundBackoffSeconds[i]);
                    return (
                      <button
                        key={p.labelEn}
                        type="button"
                        disabled={disabled}
                        onClick={() => onChangeRoundBackoffSeconds([...p.values])}
                        className={`rounded-md border px-1.5 py-0.5 text-[10px] font-medium transition-colors cursor-pointer disabled:opacity-50 ${
                          active
                            ? 'border-brand bg-brand text-white'
                            : 'border-hairline bg-surface text-secondary hover:border-brand hover:text-brand'
                        }`}
                      >
                        {isZh ? p.labelZh : p.labelEn}
                      </button>
                    );
                  })}
                </div>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5">
                {[0, 1, 2, 3].map((idx) => {
                  const defaults = [90, 180, 300, 600];
                  const val =
                    roundBackoffSeconds[idx] ??
                    roundBackoffSeconds[roundBackoffSeconds.length - 1] ??
                    defaults[idx];
                  return (
                    <label
                      key={idx}
                      className="flex items-center justify-between gap-1 rounded-lg border border-hairline bg-surface px-2 py-1"
                    >
                      <span className="text-[10px] text-muted">
                        {idx < 3
                          ? isZh
                            ? `第${idx + 1}轮后`
                            : `R${idx + 1}`
                          : isZh
                            ? '第4轮+'
                            : 'R4+'}
                      </span>
                      <input
                        type="number"
                        disabled={disabled}
                        min={60}
                        max={3600}
                        step={10}
                        value={val}
                        onChange={(e) => {
                          const parsed = Math.round(Number(e.target.value));
                          const nextVal = Number.isFinite(parsed)
                            ? Math.min(3600, Math.max(0, parsed))
                            : 60;
                          const next = [...roundBackoffSeconds];
                          const fillFallback =
                            next[next.length - 1] ?? defaults[idx] ?? 600;
                          while (next.length <= idx) {
                            next.push(fillFallback);
                          }
                          next[idx] = nextVal;
                          onChangeRoundBackoffSeconds(next);
                        }}
                        onBlur={() => {
                          const clamped = Math.max(60, Math.min(3600, Math.round(val) || 60));
                          if (clamped !== val) {
                            const next = [...roundBackoffSeconds];
                            const fillFallback =
                              next[next.length - 1] ?? defaults[idx] ?? 600;
                            while (next.length <= idx) {
                              next.push(fillFallback);
                            }
                            next[idx] = clamped;
                            onChangeRoundBackoffSeconds(next);
                          }
                        }}
                        className="w-14 bg-transparent text-right font-mono text-xs text-ink focus:outline-none disabled:opacity-60"
                      />
                    </label>
                  );
                })}
              </div>
              <p className="text-[10.5px] text-muted">
                {isZh
                  ? '防封保护：切档间隔 ≥10s、退避 ≥60s；同账号自动执行全局 10次/小时、40次/天硬限频与 outcome:5 秒熔断。'
                  : 'Anti-ban guard: tier gap >=10s, backoff >=60s; account-wide 10/hr & 40/24h assign caps and outcome:5 circuit breaker active.'}
              </p>
            </div>
          ) : (
            <span>
              {isZh
                ? `防风控间隔：切档 ${interTierCooldownSeconds}s · 轮次退避 ${roundBackoffSeconds.join('/')}s`
                : `Anti-abuse: ${interTierCooldownSeconds}s tier cooldown · ${roundBackoffSeconds.join('/')}s backoff`}
            </span>
          )}
        </div>
      )}
    </div>
  );
}

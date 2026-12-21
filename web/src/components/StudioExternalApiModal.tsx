import {
  ArrowsClockwise,
  Check,
  CircleNotch,
  Copy,
  Eye,
  EyeSlash,
  Key,
  PlugsConnected,
  ShieldCheck,
  X,
} from '@phosphor-icons/react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type {
  ApiClient,
  CustomMediaLoraRecord,
  ImagePresetInfo,
  StudioExternalApiResponse,
  StudioExternalApiRotationReason,
} from '../lib/api';
import type { Locale } from '../lib/i18n';
import { useFocusTrap } from '../lib/useFocusTrap';
import { Badge, Button } from './ui/primitives';

interface StudioExternalApiModalProps {
  open: boolean;
  onClose: () => void;
  client: ApiClient;
  locale: Locale;
  models: ImagePresetInfo[];
  loras: CustomMediaLoraRecord[];
  onNotify: (tone: 'ok' | 'danger', message: string) => void;
}

type SnippetTab = 'agent' | 'curl' | 'python';

function formatRotationReason(
  reason: StudioExternalApiRotationReason | null,
  isZh: boolean
): string {
  switch (reason) {
    case 'service_boot':
      return isZh ? '服务部署自动随机生成' : 'Auto-rotated on service deploy';
    case 'runtime_warm':
      return isZh ? '显卡开卡部署自动随机生成' : 'Auto-rotated on GPU deploy';
    case 'manual':
      return isZh ? '手动轮换生成' : 'Manually rotated';
    case 'initial':
      return isZh ? '首次初始化生成' : 'Initial key';
    default:
      return isZh ? '暂无活动 Key' : 'No active key';
  }
}

function formatTs(ms: number | null): string {
  if (!ms) return '--';
  try {
    return new Date(ms).toLocaleString();
  } catch {
    return '--';
  }
}

export function StudioExternalApiModal({
  open,
  onClose,
  client,
  locale,
  models,
  loras,
  onNotify,
}: StudioExternalApiModalProps) {
  const isZh = locale === 'zh';
  const dialogRef = useRef<HTMLDivElement | null>(null);
  useFocusTrap(dialogRef, open);

  const [data, setData] = useState<StudioExternalApiResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [revealed, setRevealed] = useState(false);
  const [snippetTab, setSnippetTab] = useState<SnippetTab>('agent');
  const [copiedTarget, setCopiedTarget] = useState<string | null>(null);

  const loadStatus = useCallback(
    async (reveal: boolean) => {
      setLoading(true);
      try {
        const res = await client.getStudioExternalApi({ reveal });
        setData(res);
      } catch (err) {
        onNotify('danger', err instanceof Error ? err.message : String(err));
      } finally {
        setLoading(false);
      }
    },
    [client, onNotify]
  );

  useEffect(() => {
    if (!open) {
      setRevealed(false);
      return;
    }
    void loadStatus(false);
  }, [open, loadStatus]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  const markCopied = (tag: string) => {
    setCopiedTarget(tag);
    window.setTimeout(() => {
      setCopiedTarget((cur) => (cur === tag ? null : cur));
    }, 1800);
  };

  const ensurePlaintextKey = async (): Promise<string | null> => {
    if (data?.plaintext_key) return data.plaintext_key;
    if (!data?.key_active) return null;
    const res = await client.getStudioExternalApi({ reveal: true });
    setData(res);
    setRevealed(true);
    return res.plaintext_key;
  };

  const copyText = async (text: string, tag: string, label: string) => {
    try {
      await navigator.clipboard.writeText(text);
      markCopied(tag);
      onNotify('ok', isZh ? `已复制${label}` : `Copied ${label}`);
    } catch {
      onNotify('danger', isZh ? '剪贴板复制失败，请手动选中复制' : 'Clipboard copy failed');
    }
  };

  const handleToggleReveal = async () => {
    if (revealed) {
      setRevealed(false);
      return;
    }
    setBusy(true);
    try {
      const res = await client.getStudioExternalApi({ reveal: true });
      setData(res);
      setRevealed(true);
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleCopyKey = async () => {
    setBusy(true);
    try {
      const key = await ensurePlaintextKey();
      if (!key) {
        onNotify('danger', isZh ? '当前没有活动 API Key' : 'No active API key');
        return;
      }
      await copyText(key, 'key', ' API Key');
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleRotateKey = async () => {
    setBusy(true);
    try {
      const res = await client.rotateStudioExternalApiKey();
      setData(res);
      setRevealed(true);
      onNotify(
        'ok',
        isZh
          ? '已随机生成新的外部 API Key（旧 Key 立即失效）'
          : 'Generated a fresh random API key (previous key revoked)'
      );
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleToggleFlag = async (
    patch: Partial<{ enabled: boolean; rotate_on_deploy: boolean; revoke_on_sleep: boolean }>
  ) => {
    setBusy(true);
    try {
      const res = await client.updateStudioExternalApi(patch, { reveal: revealed });
      setData(res);
      onNotify('ok', isZh ? '外部 API 配置已更新' : 'External API settings updated');
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const baseUrl = data?.base_url || `${window.location.origin}/v1`;
  const defaultModel = data?.default_model || 'minimax-h3-image';
  const displayKeyForSnippet =
    revealed && data?.plaintext_key
      ? data.plaintext_key
      : data?.key_prefix
        ? `${data.key_prefix}_<CLICK_COPY_OR_REVEAL>`
        : '<API_KEY>';

  const modelListLine = useMemo(() => {
    if (models.length === 0) return defaultModel;
    return models.map((m) => m.id).join(', ');
  }, [models, defaultModel]);

  const loraListLine = useMemo(() => {
    if (loras.length === 0) return isZh ? '（暂无自定义 LoRA）' : '(none uploaded)';
    return loras
      .map((l) => `${l.id} (${l.display_name}, default_strength=${l.default_strength})`)
      .join('; ');
  }, [loras, isZh]);

  const buildSnippet = useCallback(
    (tab: SnippetTab, apiKeyValue: string): string => {
      if (tab === 'agent') {
        return isZh
          ? `你可以直接调用我的私有绘图 API（OpenAI 兼容 + 异步队列）帮我扩写提示词、迭代生图或做多图参考编辑：
- Base URL: ${baseUrl}
- Authorization: Bearer ${apiKeyValue}
- 默认模型: ${defaultModel}（全部模型: ${modelListLine}）
- 已部署 LoRA: ${loraListLine}

接口清单：
1. GET  ${baseUrl}/images/status        # 检查热卡状态（ready=true 表示可直接出图）
2. GET  ${baseUrl}/models               # 查看模型默认步数/分辨率/支持模式
3. GET  ${baseUrl}/images/loras         # 查看服务端已持久化 LoRA 列表
4. POST ${baseUrl}/images/generations   # 同步文生图 (JSON: model, prompt, width, height, steps, cfg, seed, n, loras, response_format="url"|"b64_json")
5. POST ${baseUrl}/images/edits         # 同步多图编辑 (multipart: prompt, images[] 最多4张, mode="edit"|"img2img", denoise, steps, loras)
6. POST ${baseUrl}/images/tasks         # 异步提交任务（批量/高分辨率防超时），GET ${baseUrl}/images/tasks/{task_id} 轮询结果

规则：先查 /images/status；生成后把返回的签名图片 URL 或保存结果展示给我，再根据反馈继续迭代。`
          : `You can call my private GPU.Boats Image API (OpenAI-compatible + async tasks) to craft prompts, generate images, and run multi-reference edits:
- Base URL: ${baseUrl}
- Authorization: Bearer ${apiKeyValue}
- Default model: ${defaultModel} (available: ${modelListLine})
- Uploaded LoRAs: ${loraListLine}

Endpoints:
1. GET  ${baseUrl}/images/status
2. GET  ${baseUrl}/models
3. GET  ${baseUrl}/images/loras
4. POST ${baseUrl}/images/generations  (JSON: model, prompt, width, height, steps, cfg, seed, n, loras, response_format="url"|"b64_json")
5. POST ${baseUrl}/images/edits        (multipart: prompt, images[] up to 4, mode="edit"|"img2img", denoise, steps, loras)
6. POST ${baseUrl}/images/tasks        (async submit) + GET ${baseUrl}/images/tasks/{task_id} (poll)`;
      }
      if (tab === 'curl') {
        return `# 1. Check GPU status
curl -sS ${baseUrl}/images/status \\
  -H "Authorization: Bearer ${apiKeyValue}"

# 2. Generate image (txt2img)
curl -sS -X POST ${baseUrl}/images/generations \\
  -H "Authorization: Bearer ${apiKeyValue}" \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "${defaultModel}",
    "prompt": "A serene twilight mountain lake reflecting alpenglow peaks, 35mm film photography",
    "width": 1024,
    "height": 1024,
    "steps": 10,
    "response_format": "url"
  }'

# 3. Multi-reference edit (up to 4 images)
curl -sS -X POST ${baseUrl}/images/edits \\
  -H "Authorization: Bearer ${apiKeyValue}" \\
  -F "model=${defaultModel}" \\
  -F "mode=edit" \\
  -F "prompt=Keep the character from <Picture 1> in a neon rainy Tokyo alley" \\
  -F "images=@ref1.png"`;
      }
      return `from openai import OpenAI

client = OpenAI(
    base_url="${baseUrl}",
    api_key="${apiKeyValue}",
)

resp = client.images.generate(
    model="${defaultModel}",
    prompt="Cinematic studio portrait in warm golden hour window light, Leica 50mm",
    size="1024x1024",
    n=1,
    response_format="url",
    extra_body={"steps": 10, "cfg": 1.0},
)
print(resp.data[0].url)`;
    },
    [baseUrl, defaultModel, isZh, loraListLine, modelListLine]
  );

  const visibleSnippet = useMemo(
    () => buildSnippet(snippetTab, displayKeyForSnippet),
    [buildSnippet, snippetTab, displayKeyForSnippet]
  );

  const handleCopySnippet = async () => {
    setBusy(true);
    try {
      const realKey = (await ensurePlaintextKey()) || '<API_KEY>';
      const text = buildSnippet(snippetTab, realKey);
      await copyText(
        text,
        `snippet-${snippetTab}`,
        snippetTab === 'agent'
          ? isZh
            ? ' Agent 协同指令（含真实 Key）'
            : ' agent instructions (with live key)'
          : isZh
            ? '调用代码（含真实 Key）'
            : ' code snippet (with live key)'
      );
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  if (!open) return null;

  const maskedKey = data?.key_prefix
    ? `${data.key_prefix}_${'•'.repeat(24)}`
    : isZh
      ? '尚未生成活动 Key'
      : 'No active API key';

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-ink/40 backdrop-blur-[2px] p-3 sm:p-5"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-label={isZh ? '外部绘图 API 接入' : 'External Image API'}
        className="w-full max-w-2xl max-h-[90vh] flex flex-col rounded-2xl border border-hairline bg-surface shadow-2xl overflow-hidden"
      >
        {/* Header */}
        <div className="flex items-center justify-between gap-3 px-5 py-3.5 border-b border-hairline bg-canvas/70">
          <div className="flex items-center gap-2.5 min-w-0">
            <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-brand-soft text-brand">
              <PlugsConnected className="h-4.5 w-4.5" weight="duotone" />
            </span>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <h2 className="text-sm font-semibold text-ink truncate">
                  {isZh ? '外部绘图 API 接入（供 Codex / Agent 调用）' : 'External Image API'}
                </h2>
                <Badge tone={data?.enabled ? 'ok' : 'neutral'}>
                  {data?.enabled
                    ? isZh
                      ? '已启用'
                      : 'Enabled'
                    : isZh
                      ? '已关闭'
                      : 'Disabled'}
                </Badge>
              </div>
              <p className="text-[11px] text-muted truncate">
                {isZh
                  ? '独立暴露 /v1/images/* 兼容接口，管理面板与账号仍保持 IP 白名单隔离'
                  : 'Exposes OpenAI-compatible /v1/images/* while admin panel stays IP-restricted'}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label={isZh ? '关闭' : 'Close'}
            className="flex h-8 w-8 items-center justify-center rounded-xl text-muted hover:bg-subtle hover:text-ink cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto px-5 py-4 space-y-4">
          {loading && !data ? (
            <div className="flex items-center justify-center py-10 text-xs text-muted gap-2">
              <CircleNotch className="h-4 w-4 animate-spin" />
              {isZh ? '正在读取外部 API 状态...' : 'Loading external API status...'}
            </div>
          ) : (
            <>
              {/* Base URL + Ephemeral Key Card */}
              <div className="rounded-xl border border-hairline bg-canvas/70 p-3.5 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-[11px] font-medium text-secondary">
                    {isZh ? 'API 接入地址 (Base URL)' : 'API Base URL'}
                  </span>
                  <span className="inline-flex items-center gap-1 text-[11px] text-ok">
                    <ShieldCheck className="h-3.5 w-3.5" />
                    {isZh ? '最小权限：仅限生图与状态读取' : 'Scoped: endpoints:invoke, jobs:read'}
                  </span>
                </div>

                <div className="flex items-center gap-2">
                  <code className="flex-1 truncate rounded-lg border border-hairline bg-surface px-2.5 py-1.5 font-mono text-xs text-ink">
                    {baseUrl}
                  </code>
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => void copyText(baseUrl, 'base-url', ' Base URL')}
                  >
                    {copiedTarget === 'base-url' ? (
                      <Check className="h-3.5 w-3.5 text-ok" />
                    ) : (
                      <Copy className="h-3.5 w-3.5" />
                    )}
                    {isZh ? '复制' : 'Copy'}
                  </Button>
                </div>

                <div className="pt-1 border-t border-hairline/70 space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="inline-flex items-center gap-1.5 text-[11px] font-medium text-secondary">
                      <Key className="h-3.5 w-3.5 text-brand" />
                      {isZh ? '当前部署随机 API Key' : 'Active Per-Deploy Random API Key'}
                    </span>
                    <span className="text-[11px] text-muted">
                      {formatRotationReason(data?.rotation_reason ?? null, isZh)}
                      {data?.rotated_at ? ` · ${formatTs(data.rotated_at)}` : ''}
                    </span>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <code className="flex-1 min-w-[200px] truncate rounded-lg border border-hairline bg-surface px-2.5 py-1.5 font-mono text-xs text-ink select-all">
                      {revealed && data?.plaintext_key ? data.plaintext_key : maskedKey}
                    </code>
                    <Button
                      variant="secondary"
                      size="sm"
                      disabled={busy || !data?.key_active}
                      onClick={() => void handleToggleReveal()}
                      title={revealed ? (isZh ? '隐藏 Key' : 'Hide key') : isZh ? '显示明文 Key' : 'Reveal key'}
                    >
                      {revealed ? <EyeSlash className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
                      {revealed ? (isZh ? '隐藏' : 'Hide') : isZh ? '显示' : 'Show'}
                    </Button>
                    <Button
                      variant="secondary"
                      size="sm"
                      disabled={busy || !data?.key_active}
                      onClick={() => void handleCopyKey()}
                    >
                      {copiedTarget === 'key' ? (
                        <Check className="h-3.5 w-3.5 text-ok" />
                      ) : (
                        <Copy className="h-3.5 w-3.5" />
                      )}
                      {isZh ? '复制 Key' : 'Copy Key'}
                    </Button>
                    <Button
                      variant="primary"
                      size="sm"
                      disabled={busy || !data?.enabled}
                      onClick={() => void handleRotateKey()}
                    >
                      <ArrowsClockwise className={`h-3.5 w-3.5 ${busy ? 'animate-spin' : ''}`} />
                      {isZh ? '随机刷新' : 'Rotate'}
                    </Button>
                  </div>
                </div>
              </div>

              {/* Policy Toggles */}
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                <label className="flex items-start gap-2 rounded-xl border border-hairline bg-surface px-3 py-2.5 text-xs cursor-pointer hover:border-border-strong">
                  <input
                    type="checkbox"
                    disabled={busy}
                    checked={Boolean(data?.enabled)}
                    onChange={(e) => void handleToggleFlag({ enabled: e.target.checked })}
                    className="mt-0.5 rounded border-hairline accent-brand"
                  />
                  <div>
                    <div className="font-medium text-ink">
                      {isZh ? '启用外部 API' : 'Enable External API'}
                    </div>
                    <div className="text-[11px] text-muted">
                      {isZh ? '关闭后立即吊销 Key' : 'Revokes key immediately'}
                    </div>
                  </div>
                </label>

                <label className="flex items-start gap-2 rounded-xl border border-hairline bg-surface px-3 py-2.5 text-xs cursor-pointer hover:border-border-strong">
                  <input
                    type="checkbox"
                    disabled={busy}
                    checked={Boolean(data?.rotate_on_deploy)}
                    onChange={(e) => void handleToggleFlag({ rotate_on_deploy: e.target.checked })}
                    className="mt-0.5 rounded border-hairline accent-brand"
                  />
                  <div>
                    <div className="font-medium text-ink">
                      {isZh ? '每次部署随机换 Key' : 'Auto-Rotate on Deploy'}
                    </div>
                    <div className="text-[11px] text-muted">
                      {isZh ? '服务重启或新开卡自动轮换' : 'Fresh key on boot & GPU wake'}
                    </div>
                  </div>
                </label>

                <label className="flex items-start gap-2 rounded-xl border border-hairline bg-surface px-3 py-2.5 text-xs cursor-pointer hover:border-border-strong">
                  <input
                    type="checkbox"
                    disabled={busy}
                    checked={Boolean(data?.revoke_on_sleep)}
                    onChange={(e) => void handleToggleFlag({ revoke_on_sleep: e.target.checked })}
                    className="mt-0.5 rounded border-hairline accent-brand"
                  />
                  <div>
                    <div className="font-medium text-ink">
                      {isZh ? '休眠时自动作废' : 'Revoke on Sleep'}
                    </div>
                    <div className="text-[11px] text-muted">
                      {isZh ? '显卡释放后自动清空 Key' : 'Zero active key when sleeping'}
                    </div>
                  </div>
                </label>
              </div>

              {/* Agent / SDK Snippets */}
              <div className="rounded-xl border border-hairline bg-canvas/60 overflow-hidden">
                <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 border-b border-hairline bg-subtle/60">
                  <div className="inline-flex rounded-lg border border-hairline bg-surface p-0.5 text-[11px]">
                    {(
                      [
                        { id: 'agent', zh: '给 Codex / Agent 指令', en: 'Agent Prompt' },
                        { id: 'curl', zh: 'curl 示例', en: 'curl' },
                        { id: 'python', zh: 'Python SDK', en: 'Python SDK' },
                      ] as const
                    ).map((tab) => (
                      <button
                        key={tab.id}
                        type="button"
                        onClick={() => setSnippetTab(tab.id)}
                        className={`rounded-md px-2.5 py-1 font-medium transition-colors cursor-pointer ${
                          snippetTab === tab.id
                            ? 'bg-brand text-white'
                            : 'text-secondary hover:text-ink'
                        }`}
                      >
                        {isZh ? tab.zh : tab.en}
                      </button>
                    ))}
                  </div>
                  <Button
                    variant="secondary"
                    size="sm"
                    disabled={busy || !data?.key_active}
                    onClick={() => void handleCopySnippet()}
                  >
                    {copiedTarget === `snippet-${snippetTab}` ? (
                      <Check className="h-3.5 w-3.5 text-ok" />
                    ) : (
                      <Copy className="h-3.5 w-3.5" />
                    )}
                    {isZh ? '一键复制（填入真实 Key）' : 'Copy with Live Key'}
                  </Button>
                </div>

                <pre className="p-3 text-[11.5px] leading-relaxed font-mono text-ink overflow-x-auto whitespace-pre-wrap max-h-64 overflow-y-auto">
                  {visibleSnippet}
                </pre>
              </div>

              <div className="text-[11px] text-muted leading-relaxed">
                {isZh
                  ? '提示：外部 Agent 通过 /v1/images/* 生成的所有图片都会实时同步到当前工坊画廊，你可以在画廊里直接放大对比、一键拖入参考图继续编辑。'
                  : 'Tip: Images generated by external agents via /v1/images/* automatically appear in your Studio Gallery in real time.'}
              </div>
            </>
          )}
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between gap-2 px-5 py-3 border-t border-hairline bg-surface">
          <span className="text-[11px] text-muted">
            {data?.runtime_state === 'warm'
              ? isZh
                ? `当前热卡就绪：${data.active_accelerator || 'GPU'}`
                : `Warm GPU ready: ${data.active_accelerator || 'GPU'}`
              : isZh
                ? '当前显卡未就绪（外部 Agent 可先调用 /v1/images/status 探测）'
                : 'GPU not warm yet (agents can check /v1/images/status)'}
          </span>
          <Button variant="secondary" size="sm" onClick={onClose}>
            {isZh ? '关闭' : 'Close'}
          </Button>
        </div>
      </div>
    </div>
  );
}

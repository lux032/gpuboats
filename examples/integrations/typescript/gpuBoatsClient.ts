/**
 * Zero-dependency TypeScript client for GPU.Boats Scale-to-Zero Model Endpoints.
 * Drop into any Node.js 20+, Bun, Deno, or Cloudflare Workers project.
 */

export interface RerankResult {
  index: number;
  relevance_score: number;
  document?: { text: string };
}

const RETRYABLE_503_CODES = new Set([
  'ENDPOINT_WARMING',
  'ENDPOINT_DRAINING',
  'ENDPOINT_NOT_READY',
]);

const DEFAULT_MAX_RESPONSE_BYTES = 32 * 1024 * 1024; // 32 MiB cap (Pi P2-12)

export class GpuBoatsClient {
  private readonly baseUrl: string;
  private readonly apiKey: string;
  private readonly maxRetryMs: number;
  private readonly timeoutMs: number;
  private readonly maxResponseBytes: number;

  constructor(
    baseUrl: string,
    apiKey: string,
    opts: { maxRetryMs?: number; timeoutMs?: number; maxResponseBytes?: number } = {}
  ) {
    const cleaned = baseUrl.replace(/\/+$/, '');
    const parsed = new URL(cleaned);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      throw new Error(`baseUrl must use http:// or https:// (got ${baseUrl})`);
    }
    this.baseUrl = cleaned;
    this.apiKey = apiKey;
    this.maxRetryMs = Math.max(0, opts.maxRetryMs ?? 180_000);
    this.timeoutMs = Math.max(1, opts.timeoutMs ?? 180_000);
    this.maxResponseBytes = Math.max(1, Math.floor(opts.maxResponseBytes ?? DEFAULT_MAX_RESPONSE_BYTES));
  }

  private async readBoundedText(resp: Response): Promise<string> {
    const rawCl = resp.headers.get('content-length');
    if (rawCl !== null) {
      const cl = Number(rawCl.trim());
      if (Number.isFinite(cl) && cl > this.maxResponseBytes) {
        await resp.body?.cancel();
        throw new Error(
          `GPU.Boats response Content-Length (${cl}) exceeds maxResponseBytes (${this.maxResponseBytes})`
        );
      }
    }
    if (!resp.body) {
      const text = await resp.text();
      if (new TextEncoder().encode(text).byteLength > this.maxResponseBytes) {
        throw new Error(
          `GPU.Boats response exceeded maxResponseBytes (${this.maxResponseBytes})`
        );
      }
      return text;
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let totalBytes = 0;
    let out = '';
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value) {
          totalBytes += value.byteLength;
          if (totalBytes > this.maxResponseBytes) {
            await reader.cancel('Response exceeded maxResponseBytes');
            throw new Error(
              `GPU.Boats response exceeded maxResponseBytes (${this.maxResponseBytes})`
            );
          }
          out += decoder.decode(value, { stream: true });
        }
      }
      out += decoder.decode();
      return out;
    } finally {
      reader.releaseLock();
    }
  }

  private async postJson<T>(path: string, body: unknown): Promise<T> {
    const hasBudget = this.maxRetryMs > 0;
    const deadline = hasBudget
      ? performance.now() + this.maxRetryMs
      : performance.now() + this.timeoutMs;
    while (true) {
      const remainingBefore = deadline - performance.now();
      if (remainingBefore <= 0) {
        throw new Error('GPU.Boats endpoint retry deadline exceeded');
      }
      const reqTimeoutMs = Math.max(1, Math.floor(Math.min(this.timeoutMs, remainingBefore)));
      const resp = await fetch(`${this.baseUrl}${path}`, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${this.apiKey}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(body),
        redirect: 'error',
        signal: AbortSignal.timeout(reqTimeoutMs),
      });
      if (resp.status === 503) {
        const errText = await this.readBoundedText(resp);
        let errCode = '';
        try {
          const parsed = JSON.parse(errText) as { error_code?: unknown };
          if (typeof parsed?.error_code === 'string') {
            errCode = parsed.error_code;
          }
        } catch {
          errCode = '';
        }
        const remaining = deadline - performance.now();
        if (hasBudget && RETRYABLE_503_CODES.has(errCode) && remaining > 0) {
          const retryHdr = resp.headers.get('retry-after');
          const parsedRetry = retryHdr !== null ? Number(retryHdr) : 5;
          const waitSec = Number.isFinite(parsedRetry) && parsedRetry >= 0 ? parsedRetry : 5;
          const sleepMs = Math.min(Math.max(1000, waitSec * 1000), remaining);
          if (sleepMs > 0) {
            await new Promise((r) => setTimeout(r, sleepMs));
            if (performance.now() < deadline) {
              continue;
            }
          }
        }
        throw new Error(`GPU.Boats HTTP 503: ${errText}`);
      }
      if (!resp.ok) {
        const text = await this.readBoundedText(resp);
        throw new Error(`GPU.Boats HTTP ${resp.status}: ${text}`);
      }
      return JSON.parse(await this.readBoundedText(resp)) as T;
    }
  }

  /** Invoke an OpenAI-compatible Scale-to-Zero embedding endpoint. */
  async embeddings(
    endpointId: string,
    input: string[],
    opts: { normalize?: boolean; wait?: boolean } = {}
  ): Promise<number[][]> {
    const res = await this.postJson<{
      data: Array<{ index: number; embedding: number[] }>;
    }>(`/api/v1/endpoints/${encodeURIComponent(endpointId)}/embeddings`, {
      input,
      normalize: opts.normalize ?? true,
      wait: opts.wait ?? true,
    });
    return res.data.map((d) => d.embedding);
  }

  /** Invoke a Cohere/Jina-compatible Scale-to-Zero rerank endpoint. */
  async rerank(
    endpointId: string,
    query: string,
    documents: string[],
    opts: { topN?: number; returnDocuments?: boolean; wait?: boolean } = {}
  ): Promise<RerankResult[]> {
    const res = await this.postJson<{ results: RerankResult[] }>(
      `/api/v1/endpoints/${encodeURIComponent(endpointId)}/rerank`,
      {
        query,
        documents,
        top_n: opts.topN,
        return_documents: opts.returnDocuments ?? false,
        wait: opts.wait ?? true,
      }
    );
    return res.results;
  }

  /** Invoke an OpenAI-compatible Scale-to-Zero LLM chat endpoint (e.g. Qwen 27B/35B). */
  async chat(
    endpointId: string,
    messages: Array<{ role: 'system' | 'user' | 'assistant'; content: string }>,
    opts: { maxTokens?: number; temperature?: number; wait?: boolean } = {}
  ): Promise<string> {
    const res = await this.postJson<{
      choices: Array<{ message: { content: string } }>;
    }>(`/api/v1/endpoints/${encodeURIComponent(endpointId)}/chat/completions`, {
      messages,
      max_tokens: opts.maxTokens ?? 512,
      temperature: opts.temperature ?? 0.7,
      wait: opts.wait ?? true,
    });
    return res.choices[0]?.message.content ?? '';
  }

  /**
   * Verify X-GpuBoats-Signature (HMAC-SHA256) with 5-minute replay window using Web Crypto.
   * Works across Node.js 20+, Bun, Deno, and Cloudflare Workers.
   */
  static async verifyWebhookSignature(
    secret: string,
    timestampHeader: string | null | undefined,
    signatureHeader: string | null | undefined,
    rawBody: Uint8Array | string
  ): Promise<boolean> {
    if (!timestampHeader || !signatureHeader) return false;
    const sig = signatureHeader.trim();
    if (!sig.startsWith('sha256=')) return false;
    const ts = Number.parseInt(timestampHeader.trim(), 10);
    if (!Number.isFinite(ts) || String(ts) !== timestampHeader.trim()) return false;
    if (Math.abs(Date.now() / 1000 - ts) > 300) return false;

    const enc = new TextEncoder();
    const key = await crypto.subtle.importKey(
      'raw',
      enc.encode(secret),
      { name: 'HMAC', hash: 'SHA-256' },
      false,
      ['sign']
    );
    const prefixBytes = enc.encode(`${ts}.`);
    const bodyBytes = typeof rawBody === 'string' ? enc.encode(rawBody) : rawBody;
    const msg = new Uint8Array(prefixBytes.length + bodyBytes.length);
    msg.set(prefixBytes, 0);
    msg.set(bodyBytes, prefixBytes.length);

    const mac = new Uint8Array(await crypto.subtle.sign('HMAC', key, msg));
    const expected =
      'sha256=' + Array.from(mac, (b) => b.toString(16).padStart(2, '0')).join('');
    if (expected.length !== sig.length) return false;
    let diff = 0;
    for (let i = 0; i < expected.length; i += 1) {
      diff |= expected.charCodeAt(i) ^ sig.charCodeAt(i);
    }
    return diff === 0;
  }
}

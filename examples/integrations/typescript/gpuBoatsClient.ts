/**
 * Zero-dependency TypeScript client for GPU.Boats Scale-to-Zero Model Endpoints.
 * Drop into any Node.js 20+, Bun, Deno, or Cloudflare Workers project.
 */

export interface RerankResult {
  index: number;
  relevance_score: number;
  document?: { text: string };
}

export class GpuBoatsClient {
  private readonly baseUrl: string;
  private readonly apiKey: string;
  private readonly maxRetryMs: number;

  constructor(baseUrl: string, apiKey: string, opts: { maxRetryMs?: number } = {}) {
    this.baseUrl = baseUrl.replace(/\/+$/, '');
    this.apiKey = apiKey;
    this.maxRetryMs = Math.max(0, opts.maxRetryMs ?? 180_000);
  }

  private async postJson<T>(path: string, body: unknown): Promise<T> {
    const deadline = Date.now() + this.maxRetryMs;
    while (true) {
      const resp = await fetch(`${this.baseUrl}${path}`, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${this.apiKey}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(body),
      });
      if (resp.status === 503 && Date.now() < deadline) {
        const retryHdr = resp.headers.get('retry-after');
        const waitSec = retryHdr && Number.isFinite(Number(retryHdr)) ? Number(retryHdr) : 5;
        const sleepMs = Math.min(Math.max(1000, waitSec * 1000), Math.max(0, deadline - Date.now()));
        if (sleepMs > 0) {
          await new Promise((r) => setTimeout(r, sleepMs));
          continue;
        }
      }
      if (!resp.ok) {
        const text = await resp.text();
        throw new Error(`GPU.Boats HTTP ${resp.status}: ${text}`);
      }
      return (await resp.json()) as T;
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
}

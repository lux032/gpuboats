/**
 * Zero-dependency TypeScript client for Colab.casa Scale-to-Zero Model Endpoints.
 * Drop into any Node.js 20+, Bun, Deno, or Cloudflare Workers project.
 */

export interface RerankResult {
  index: number;
  relevance_score: number;
  document?: { text: string };
}

export class ColabCasaClient {
  private readonly baseUrl: string;
  private readonly apiKey: string;

  constructor(baseUrl: string, apiKey: string) {
    this.baseUrl = baseUrl.replace(/\/+$/, '');
    this.apiKey = apiKey;
  }

  private async postJson<T>(path: string, body: unknown): Promise<T> {
    const resp = await fetch(`${this.baseUrl}${path}`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${this.apiKey}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(body),
    });
    if (!resp.ok) {
      const text = await resp.text();
      throw new Error(`Colab.casa HTTP ${resp.status}: ${text}`);
    }
    return (await resp.json()) as T;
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

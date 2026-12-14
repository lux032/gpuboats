export interface ModelPresetInfo {
  id: string;
  display_name: string;
  category: 'rag' | 'llm' | 'audio' | 'document' | 'benchmark';
  params_b: number;
  default_quant: 'fp32' | 'fp16' | 'bf16' | 'fp8' | 'awq-4bit' | 'q4';
  recommended_template: string;
  notes: string;
}

export interface AcceleratorFit {
  accelerator: string;
  vram_gb: number;
  status: 'recommended' | 'fits' | 'incompatible_arch' | 'oom';
  estimated_cu_per_hour: number;
  estimated_job_cu: number;
  runs_per_100_cu: number;
  reason: string;
}

export interface EstimateFitResponse {
  model_id: string | null;
  source: 'preset' | 'hf_hub' | 'manual' | 'name_heuristic';
  params_b: number;
  quantization: string;
  weights_gb: number;
  kv_cache_gb: number;
  overhead_gb: number;
  total_vram_gb: number;
  recommended_accelerator: string | null;
  detected_revision: string | null;
  accelerators: AcceleratorFit[];
  suggestion: string | null;
  notes: string[];
}

export interface ProviderInfo {
  name: string;
  supports_usage_query: boolean;
  supports_session_list: boolean;
  supports_named_sessions: boolean;
  supports_gpu_selection: boolean;
  supports_file_transfer: boolean;
  supports_endpoints?: boolean;
  supports_persistent_background_process?: boolean;
  billing_unit?: string;
  execution_model?: string;
  accelerators: string[];
}

export interface AccountRecord {
  id: string;
  provider: string;
  label: string;
  email: string | null;
  status: 'active' | 'frozen' | 'auth_expired' | 'disabled';
  cu_balance: number | null;
  billing_unit?: string | null;
  voucher_balance?: number | null;
  max_monthly_cu: number | null;
  created_at: number;
}

export interface UsageSnapshot {
  account_id: string;
  cu_balance: number;
  usage_rate_per_hr: number | null;
  active_assignments: number;
  sampled_at: number;
  billing_unit?: string;
  voucher_balance?: number | null;
}

export interface JobRecord {
  id: string;
  account_id: string;
  idempotency_key: string;
  template_name: string | null;
  status: string;
  runtime_id: string | null;
  runtime_cleanup_state: string;
  timeout_seconds: number;
  max_cu_budget: number;
  estimated_cu: number;
  error_code: string | null;
  error_message: string | null;
  created_at: number;
  updated_at: number;
  started_at: number | null;
  finished_at: number | null;
  payload: Record<string, unknown>;
}

export interface RuntimeRecord {
  id: string;
  account_id: string;
  job_id: string | null;
  attempt_token: string;
  provider_runtime_id: string | null;
  accelerator: string;
  state: string;
  created_at: number;
  last_seen_at: number;
  stopped_at: number | null;
}

export interface TemplateInfo {
  name: string;
  version: string;
  description: string;
  recommended_accelerators: string[];
  default_timeout_seconds: number;
  max_timeout_seconds: number;
  estimated_cu_per_hour: Record<string, number>;
  parameters_schema: {
    type?: string;
    required?: string[];
    properties?: Record<
      string,
      {
        type?: string;
        enum?: string[];
        default?: unknown;
        minimum?: number;
        maximum?: number;
      }
    >;
  };
  expected_inputs: Array<{ filename: string; remote_path: string }>;
  expected_outputs: Array<{ filename: string; remote_path: string }>;
  content_sha256: string;
}

export interface ArtifactRecord {
  id: string;
  job_id: string;
  direction: 'input' | 'output';
  filename: string;
  size_bytes: number;
  sha256: string;
  created_at: number;
}

export interface ApiKeyRecord {
  id: string;
  name: string;
  key_prefix: string;
  scopes: string[];
  revoked_at: number | null;
  created_at: number;
}

export interface CreateApiKeyResponse {
  api_key: ApiKeyRecord;
  plaintext_key: string;
}

export interface WebhookRecord {
  id: string;
  name: string;
  url: string;
  events: string[];
  enabled: boolean;
  created_at: number;
}

export interface CreateWebhookResponse {
  webhook: WebhookRecord;
  signing_secret: string;
}

export interface WebhookDeliveryRecord {
  id: string;
  webhook_id: string;
  event_type: string;
  status: 'pending' | 'delivered' | 'failed';
  attempts: number;
  http_status: number | null;
  error_message: string | null;
  created_at: number;
  delivered_at: number | null;
}

export interface WebhookTestResponse {
  status: 'delivered' | 'failed';
  http_status: number | null;
  error_class: string | null;
}

export interface ModelEndpointRecord {
  id: string;
  name: string;
  capability: 'embedding' | 'rerank' | 'llm';
  engine?: 'auto' | 'vllm' | 'strata' | 'magnitude';
  account_id: string;
  model_name: string;
  model_revision: string | null;
  quantization: string;
  accelerator: string;
  idle_ttl_seconds: number;
  max_session_seconds: number;
  max_daily_cu: number;
  daily_estimated_cu: number;
  daily_cu_date: string;
  state: 'sleeping' | 'warming' | 'warm' | 'stopping' | 'error';
  lease_epoch: number;
  provider_runtime_id: string | null;
  session_name: string | null;
  worker_port: number;
  warmed_at: number | null;
  last_invoked_at: number | null;
  last_health_at: number | null;
  health_failures: number;
  last_error: string | null;
  created_at: number;
  updated_at: number;
}

export interface ConnectionProbeResult {
  providers: ProviderInfo[];
  hasAdminScope: boolean;
}

export class ApiError extends Error {
  status: number;
  errorCode: string | null;
  fieldErrors: string[];
  isNetworkError: boolean;

  constructor(
    message: string,
    opts: {
      status: number;
      errorCode?: string | null;
      fieldErrors?: string[];
      isNetworkError?: boolean;
    }
  ) {
    super(message);
    this.name = 'ApiError';
    this.status = opts.status;
    this.errorCode = opts.errorCode ?? null;
    this.fieldErrors = opts.fieldErrors ?? [];
    this.isNetworkError = Boolean(opts.isNetworkError);
  }
}

async function parseErrorResponse(resp: Response): Promise<ApiError> {
  let message = `HTTP ${resp.status}`;
  let errorCode: string | null = null;
  const fieldErrors: string[] = [];

  if (resp.status === 413) {
    message = '文件大小超过服务端限制（单文件上限 50 MB）';
    errorCode = 'PAYLOAD_TOO_LARGE';
  }

  try {
    const body = (await resp.json()) as {
      error_code?: string;
      message?: string;
      detail?:
        | string
        | Array<{ loc?: Array<string | number>; msg?: string; type?: string }>;
    };
    if (body.error_code) {
      errorCode = body.error_code;
    }
    if (body.message) {
      message = body.error_code ? `${body.error_code}: ${body.message}` : body.message;
    } else if (typeof body.detail === 'string') {
      message = body.detail;
    } else if (Array.isArray(body.detail) && body.detail.length > 0) {
      for (const item of body.detail) {
        const loc = Array.isArray(item.loc)
          ? item.loc.filter((p) => p !== 'body').join('.')
          : '';
        const msg = item.msg ?? 'invalid value';
        fieldErrors.push(loc ? `${loc}: ${msg}` : msg);
      }
      errorCode = errorCode ?? 'VALIDATION_ERROR';
      message = `参数校验失败：${fieldErrors.join('；')}`;
    }
  } catch {
    // non-JSON response body
  }

  return new ApiError(message, {
    status: resp.status,
    errorCode,
    fieldErrors,
    isNetworkError: false,
  });
}

export interface JobsPageParams {
  limit?: number;
  offset?: number;
  status?: string;
  accountId?: string;
  templateName?: string;
  q?: string;
}

export interface JobsPageResult {
  items: JobRecord[];
  total: number;
  limit: number;
  offset: number;
}

export class ApiClient {
  private apiKey: string;

  constructor(apiKey: string) {
    this.apiKey = apiKey;
  }

  private async requestWithResponse<T>(
    path: string,
    init?: RequestInit
  ): Promise<{ data: T; headers: Headers }> {
    const headers = new Headers(init?.headers);
    if (this.apiKey) {
      headers.set('Authorization', `Bearer ${this.apiKey}`);
    }
    if (init?.body && !headers.has('Content-Type')) {
      headers.set('Content-Type', 'application/json');
    }
    let resp: Response;
    try {
      resp = await fetch(path, { ...init, headers });
    } catch (err) {
      throw new ApiError(
        err instanceof Error
          ? `无法连接控制平面（${err.message}）`
          : '无法连接控制平面，请检查服务是否运行',
        { status: 0, errorCode: 'NETWORK_ERROR', isNetworkError: true }
      );
    }
    if (!resp.ok) {
      throw await parseErrorResponse(resp);
    }
    return { data: (await resp.json()) as T, headers: resp.headers };
  }

  private async request<T>(path: string, init?: RequestInit): Promise<T> {
    const { data } = await this.requestWithResponse<T>(path, init);
    return data;
  }

  async probeConnection(): Promise<ConnectionProbeResult> {
    const providers = await this.listProviders();
    let hasAdminScope = false;
    try {
      await this.request<unknown[]>('/api/v1/api-keys');
      hasAdminScope = true;
    } catch (err) {
      if (err instanceof ApiError && err.status === 403) {
        hasAdminScope = false;
      } else {
        throw err;
      }
    }
    return { providers, hasAdminScope };
  }

  listProviders(): Promise<ProviderInfo[]> {
    return this.request('/api/v1/providers');
  }

  listModelPresets(): Promise<ModelPresetInfo[]> {
    return this.request('/api/v1/estimator/presets');
  }

  estimateModelFit(body: {
    model_id?: string;
    params_b?: number;
    quantization: string;
    task_type: string;
    context_length: number;
    estimated_minutes: number;
    fetch_hf?: boolean;
  }): Promise<EstimateFitResponse> {
    return this.request('/api/v1/estimator/check', {
      method: 'POST',
      body: JSON.stringify(body),
    });
  }

  listAccounts(): Promise<AccountRecord[]> {
    return this.request('/api/v1/accounts');
  }

  createAccount(
    id: string,
    label: string,
    provider = 'colab',
    credentials?: Record<string, unknown>
  ): Promise<AccountRecord> {
    const body: Record<string, unknown> = { id, label, provider };
    if (credentials) {
      body.credentials = credentials;
    }
    return this.request('/api/v1/accounts', {
      method: 'POST',
      body: JSON.stringify(body),
    });
  }

  syncUsage(accountId: string): Promise<UsageSnapshot> {
    return this.request(`/api/v1/accounts/${encodeURIComponent(accountId)}/usage/sync`, {
      method: 'POST',
    });
  }

  unfreezeAccount(accountId: string): Promise<AccountRecord> {
    return this.request(`/api/v1/accounts/${encodeURIComponent(accountId)}/unfreeze`, {
      method: 'POST',
    });
  }

  listTemplates(): Promise<TemplateInfo[]> {
    return this.request('/api/v1/templates');
  }

  runTemplate(
    name: string,
    body: {
      account_id: string;
      idempotency_key: string;
      accelerator: string;
      params: Record<string, unknown>;
      timeout_seconds: number;
      max_cu_budget: number;
      input_artifact_ids?: string[];
    }
  ): Promise<JobRecord> {
    return this.request(`/api/v1/templates/${encodeURIComponent(name)}/run`, {
      method: 'POST',
      body: JSON.stringify(body),
    });
  }

  listJobs(limit = 50): Promise<JobRecord[]> {
    return this.request(`/api/v1/jobs?limit=${limit}`);
  }

  async listJobsPage(params: JobsPageParams = {}): Promise<JobsPageResult> {
    const limit = Math.max(1, Math.min(200, params.limit ?? 10));
    const offset = Math.max(0, params.offset ?? 0);
    const qs = new URLSearchParams();
    qs.set('limit', String(limit));
    qs.set('offset', String(offset));
    if (params.status && params.status !== 'all') qs.set('status', params.status);
    if (params.accountId && params.accountId !== 'all') qs.set('account_id', params.accountId);
    if (params.templateName && params.templateName !== 'all') {
      qs.set('template_name', params.templateName);
    }
    if (params.q && params.q.trim()) qs.set('q', params.q.trim());

    const { data, headers } = await this.requestWithResponse<JobRecord[]>(
      `/api/v1/jobs?${qs.toString()}`
    );
    const headerTotal = Number(headers.get('X-Total-Count'));
    const total = Number.isFinite(headerTotal) && headerTotal >= 0 ? headerTotal : data.length;
    return { items: data, total, limit, offset };
  }

  getJob(jobId: string): Promise<JobRecord> {
    return this.request(`/api/v1/jobs/${encodeURIComponent(jobId)}`);
  }

  cancelJob(jobId: string): Promise<JobRecord> {
    return this.request(`/api/v1/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: 'POST',
    });
  }

  getJobLogs(
    jobId: string,
    offset = 0,
    limitBytes = 65536
  ): Promise<{ job_id?: string; offset?: number; content: string; next_offset: number }> {
    return this.request(
      `/api/v1/jobs/${encodeURIComponent(jobId)}/logs?offset=${offset}&limit_bytes=${limitBytes}`
    );
  }

  listJobArtifacts(jobId: string): Promise<ArtifactRecord[]> {
    return this.request(`/api/v1/jobs/${encodeURIComponent(jobId)}/artifacts`);
  }

  async uploadStagedInput(file: File): Promise<ArtifactRecord> {
    const form = new FormData();
    form.append('file', file);
    const headers = new Headers();
    if (this.apiKey) {
      headers.set('Authorization', `Bearer ${this.apiKey}`);
    }
    let resp: Response;
    try {
      resp = await fetch('/api/v1/uploads', {
        method: 'POST',
        headers,
        body: form,
      });
    } catch (err) {
      throw new ApiError(
        err instanceof Error ? `上传失败（${err.message}）` : '上传失败，无法连接控制平面',
        { status: 0, errorCode: 'NETWORK_ERROR', isNetworkError: true }
      );
    }
    if (!resp.ok) {
      throw await parseErrorResponse(resp);
    }
    return (await resp.json()) as ArtifactRecord;
  }

  async downloadArtifact(artifactId: string, filename: string): Promise<void> {
    const headers = new Headers();
    if (this.apiKey) {
      headers.set('Authorization', `Bearer ${this.apiKey}`);
    }
    let resp: Response;
    try {
      resp = await fetch(`/api/v1/artifacts/${encodeURIComponent(artifactId)}/download`, {
        headers,
      });
    } catch (err) {
      throw new ApiError(
        err instanceof Error ? `下载失败（${err.message}）` : '下载失败，网络异常',
        { status: 0, errorCode: 'NETWORK_ERROR', isNetworkError: true }
      );
    }
    if (!resp.ok) {
      throw await parseErrorResponse(resp);
    }
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    try {
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  listRuntimes(): Promise<RuntimeRecord[]> {
    return this.request('/api/v1/runtimes');
  }

  stopRuntime(runtimeId: string): Promise<RuntimeRecord> {
    return this.request(`/api/v1/runtimes/${encodeURIComponent(runtimeId)}/stop`, {
      method: 'POST',
    });
  }

  // --- API Keys ---

  listApiKeys(): Promise<ApiKeyRecord[]> {
    return this.request('/api/v1/api-keys');
  }

  createApiKey(name: string, scopes: string[]): Promise<CreateApiKeyResponse> {
    return this.request('/api/v1/api-keys', {
      method: 'POST',
      body: JSON.stringify({ name, scopes }),
    });
  }

  revokeApiKey(keyId: string): Promise<ApiKeyRecord> {
    return this.request(`/api/v1/api-keys/${encodeURIComponent(keyId)}/revoke`, {
      method: 'POST',
    });
  }

  // --- Webhooks ---

  listWebhooks(): Promise<WebhookRecord[]> {
    return this.request('/api/v1/webhooks');
  }

  createWebhook(
    name: string,
    url: string,
    events: string[]
  ): Promise<CreateWebhookResponse> {
    return this.request('/api/v1/webhooks', {
      method: 'POST',
      body: JSON.stringify({ name, url, events }),
    });
  }

  async deleteWebhook(webhookId: string): Promise<void> {
    const headers = new Headers();
    if (this.apiKey) headers.set('Authorization', `Bearer ${this.apiKey}`);
    const resp = await fetch(`/api/v1/webhooks/${encodeURIComponent(webhookId)}`, {
      method: 'DELETE',
      headers,
    });
    if (!resp.ok) throw await parseErrorResponse(resp);
  }

  testWebhook(webhookId: string): Promise<WebhookTestResponse> {
    return this.request(`/api/v1/webhooks/${encodeURIComponent(webhookId)}/test`, {
      method: 'POST',
    });
  }

  listWebhookDeliveries(webhookId: string): Promise<WebhookDeliveryRecord[]> {
    return this.request(
      `/api/v1/webhooks/${encodeURIComponent(webhookId)}/deliveries?limit=25`
    );
  }

  // --- Scale-to-Zero Model Endpoints ---

  listEndpoints(): Promise<ModelEndpointRecord[]> {
    return this.request('/api/v1/endpoints');
  }

  createEndpoint(body: {
    id: string;
    name: string;
    capability: 'embedding' | 'rerank' | 'llm';
    engine?: 'auto' | 'vllm' | 'strata' | 'magnitude';
    account_id: string;
    model_name: string;
    quantization: string;
    accelerator: string;
    idle_ttl_seconds: number;
    max_session_seconds: number;
    max_daily_cu: number;
  }): Promise<ModelEndpointRecord> {
    return this.request('/api/v1/endpoints', {
      method: 'POST',
      body: JSON.stringify(body),
    });
  }

  async deleteEndpoint(endpointId: string): Promise<void> {
    const headers = new Headers();
    if (this.apiKey) headers.set('Authorization', `Bearer ${this.apiKey}`);
    const resp = await fetch(`/api/v1/endpoints/${encodeURIComponent(endpointId)}`, {
      method: 'DELETE',
      headers,
    });
    if (!resp.ok) throw await parseErrorResponse(resp);
  }

  wakeEndpoint(endpointId: string): Promise<ModelEndpointRecord> {
    return this.request(`/api/v1/endpoints/${encodeURIComponent(endpointId)}/wake`, {
      method: 'POST',
    });
  }

  sleepEndpoint(endpointId: string): Promise<ModelEndpointRecord> {
    return this.request(`/api/v1/endpoints/${encodeURIComponent(endpointId)}/sleep`, {
      method: 'POST',
    });
  }

  invokeEndpointEmbeddings(
    endpointId: string,
    input: string | string[]
  ): Promise<Record<string, unknown>> {
    return this.request(`/api/v1/endpoints/${encodeURIComponent(endpointId)}/embeddings`, {
      method: 'POST',
      body: JSON.stringify({ input, normalize: true, wait: true }),
    });
  }

  invokeEndpointRerank(
    endpointId: string,
    query: string,
    documents: string[]
  ): Promise<Record<string, unknown>> {
    return this.request(`/api/v1/endpoints/${encodeURIComponent(endpointId)}/rerank`, {
      method: 'POST',
      body: JSON.stringify({ query, documents, return_documents: true, wait: true }),
    });
  }

  invokeEndpointChat(
    endpointId: string,
    prompt: string
  ): Promise<Record<string, unknown>> {
    return this.request(
      `/api/v1/endpoints/${encodeURIComponent(endpointId)}/chat/completions`,
      {
        method: 'POST',
        body: JSON.stringify({
          messages: [{ role: 'user', content: prompt }],
          max_tokens: 256,
          temperature: 0.7,
          wait: true,
        }),
      }
    );
  }
}

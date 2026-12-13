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
  accelerators: string[];
}

export interface AccountRecord {
  id: string;
  provider: string;
  label: string;
  email: string | null;
  status: 'active' | 'frozen' | 'auth_expired' | 'disabled';
  cu_balance: number | null;
  max_monthly_cu: number | null;
  created_at: number;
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

export class ApiClient {
  private apiKey: string;

  constructor(apiKey: string) {
    this.apiKey = apiKey;
  }

  private async request<T>(path: string, init?: RequestInit): Promise<T> {
    const headers = new Headers(init?.headers);
    if (this.apiKey) {
      headers.set('Authorization', `Bearer ${this.apiKey}`);
    }
    if (init?.body && !headers.has('Content-Type')) {
      headers.set('Content-Type', 'application/json');
    }
    const resp = await fetch(path, { ...init, headers });
    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try {
        const body = (await resp.json()) as { error_code?: string; message?: string };
        if (body.message) {
          detail = `${body.error_code ?? resp.status}: ${body.message}`;
        }
      } catch {
        // ignore JSON parse failure
      }
      throw new Error(detail);
    }
    return (await resp.json()) as T;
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

  syncUsage(accountId: string): Promise<{ cu_balance: number }> {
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

  listJobs(): Promise<JobRecord[]> {
    return this.request('/api/v1/jobs?limit=50');
  }

  cancelJob(jobId: string): Promise<JobRecord> {
    return this.request(`/api/v1/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: 'POST',
    });
  }

  getJobLogs(jobId: string): Promise<{ content: string; next_offset: number }> {
    return this.request(`/api/v1/jobs/${encodeURIComponent(jobId)}/logs`);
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
    const resp = await fetch('/api/v1/uploads', {
      method: 'POST',
      headers,
      body: form,
    });
    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try {
        const body = (await resp.json()) as { error_code?: string; message?: string };
        if (body.message) {
          detail = `${body.error_code ?? resp.status}: ${body.message}`;
        }
      } catch {
        // ignore
      }
      throw new Error(detail);
    }
    return (await resp.json()) as ArtifactRecord;
  }

  async downloadArtifact(artifactId: string, filename: string): Promise<void> {
    const headers = new Headers();
    if (this.apiKey) {
      headers.set('Authorization', `Bearer ${this.apiKey}`);
    }
    const resp = await fetch(`/api/v1/artifacts/${encodeURIComponent(artifactId)}/download`, {
      headers,
    });
    if (!resp.ok) {
      throw new Error(`Download failed (HTTP ${resp.status})`);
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
}

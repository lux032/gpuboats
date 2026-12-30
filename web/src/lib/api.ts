export interface ModelPresetInfo {
  id: string;
  display_name: string;
  category: 'rag' | 'llm' | 'audio' | 'document' | 'benchmark' | 'realtime_omni';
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
  supports_high_mem?: boolean;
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
  assign_proxy_configured?: boolean;
  assign_proxy_hint?: string | null;
  assign_attempts_1h?: number;
  assign_limit_1h?: number | null;
  assign_attempts_24h?: number;
  assign_limit_24h?: number | null;
  assign_next_available_at?: number | null;
  created_at: number;
}

export interface RemoteSessionInfo {
  endpoint_id: string;
  local_name: string | null;
  hardware: string;
  accelerator: string;
  shape: string;
  high_mem: boolean;
  external: boolean;
  bound_endpoint_id: string | null;
  bound_endpoint_name: string | null;
  bound_job_id: string | null;
  adoptable: boolean;
  compatible: boolean | null;
  recommended_max_model_len: number | null;
  incompatibility_reason: string | null;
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
  owner_user_id?: string | null;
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

export interface JobCancelResponse {
  id: string;
  status: string;
  runtime_cleanup_state: string;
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
  owner_user_id?: string | null;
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

export type EndpointLifecycleMode = 'scale_to_zero' | 'always_on';
export type EndpointPauseReason =
  | 'manual'
  | 'daily_budget'
  | 'monthly_budget'
  | 'kill_switch'
  | 'self_heal_exhausted'
  | 'account_inactive'
  | 'hunt_timeout'
  | 'anti_abuse_guard'
  | 'hunt_rate_limited';

export type EndpointCapabilityKind = 'embedding' | 'rerank' | 'llm' | 'image' | 'audio';
export type EndpointEngineKind = 'auto' | 'vllm' | 'llamacpp' | 'strata' | 'magnitude' | 'comfyui';
export type ImageGenMode = 'txt2img' | 'img2img' | 'edit';

export interface AcceleratorTierSpec {
  accelerator: string;
  high_mem: boolean;
}

export interface HuntingConfig {
  enabled: boolean;
  inter_tier_cooldown_seconds: number;
  round_backoff_seconds: number[];
  max_duration_seconds: number;
}

export type MediaFamily = 'anima' | 'sdxl' | 'qwen_image' | 'minimax_h3_image' | 'moss_image';
export type MediaKind = 'image' | 'video';
export type MediaTaskStatus =
  | 'queued'
  | 'downloading'
  | 'running'
  | 'uploading'
  | 'succeeded'
  | 'failed'
  | 'cancelled';

export type StudioScheduleTimezone = 'Asia/Singapore' | 'Asia/Tokyo';
export type StudioScheduleRepeat = 'daily' | 'weekdays' | 'once';
export type StudioScheduleBehavior = 'hunt' | 'once';

export interface StudioScheduleConfig {
  enabled: boolean;
  timezone: StudioScheduleTimezone;
  repeat: StudioScheduleRepeat;
  time_hhmm: string;
  once_date?: string | null;
  behavior: StudioScheduleBehavior;
  last_triggered_key?: string | null;
}

export interface UpsertMediaStudioRuntimeRequest {
  account_id?: string | null;
  name?: string | null;
  accelerator_fallback: AcceleratorTierSpec[];
  hunting_config: HuntingConfig;
  max_daily_cu: number;
  idle_ttl_seconds: number;
  max_session_seconds?: number;
  schedule_config?: StudioScheduleConfig | null;
  prewarm_model_id?: string | null;
  prewarm_load_vram?: boolean;
}

export interface PrewarmProgressSnapshot {
  status: 'idle' | 'downloading' | 'loading' | 'ready' | 'yielded' | 'error';
  model_id: string | null;
  detail: string;
  current_file: string | null;
  file_index: number;
  file_total: number;
  downloaded_bytes: number;
  total_bytes: number;
  percent: number | null;
  speed_mb_s: number | null;
  eta_seconds: number | null;
  updated_at: number | null;
}

export interface MediaStudioRuntimeLogsResponse {
  configured: boolean;
  runtime_id: string | null;
  state: ModelEndpointRecord['state'];
  engine?: string | null;
  active_accelerator: string | null;
  active_high_mem: boolean;
  active_max_model_len?: number | null;
  deploy_stage: string;
  deploy_stage_detail: string;
  prewarm_status: PrewarmProgressSnapshot | null;
  free_disk_gb: number | null;
  downloaded_assets: string[];
  control_plane_logs: string[];
  remote_worker_logs: string[];
  updated_at: number | null;
}

export type EndpointRuntimeLogsResponse = MediaStudioRuntimeLogsResponse;

export interface TelegramNotificationConfig {
  enabled: boolean;
  chat_id: string;
  bot_token_configured: boolean;
  bot_token_hint: string | null;
  notify_on_warm: boolean;
  notify_on_prewarm_ready: boolean;
  notify_on_error: boolean;
  notify_on_sleep: boolean;
}

export interface UpdateTelegramNotificationRequest {
  enabled: boolean;
  chat_id: string;
  bot_token?: string | null;
  notify_on_warm: boolean;
  notify_on_prewarm_ready: boolean;
  notify_on_error: boolean;
  notify_on_sleep: boolean;
}

export interface TelegramTestResponse {
  ok: boolean;
  detail: string;
}

export interface MediaStudioRuntimeResponse {
  configured: boolean;
  runtime_id: string | null;
  name: string;
  account_id: string | null;
  state: ModelEndpointRecord['state'];
  accelerator: string;
  active_accelerator: string | null;
  active_high_mem: boolean;
  adopted_external?: boolean;
  accelerator_fallback: AcceleratorTierSpec[];
  hunting_config: HuntingConfig;
  hunting_started_at: number | null;
  hunting_attempts: number;
  next_hunt_at: number | null;
  hunting_status_detail: string | null;
  pause_reason: EndpointPauseReason | null;
  last_error: string | null;
  daily_estimated_cu: number;
  max_daily_cu: number;
  idle_ttl_seconds: number;
  max_session_seconds: number;
  warmed_at: number | null;
  last_invoked_at: number | null;
  schedule_config: StudioScheduleConfig | null;
  next_schedule_run_at: number | null;
  next_schedule_label: string | null;
  prewarm_model_id?: string | null;
  prewarm_load_vram?: boolean;
  deploy_stage?: string | null;
  deploy_stage_detail?: string | null;
  prewarm_status?: PrewarmProgressSnapshot | null;
}

export interface ImagePresetAssetInfo {
  repo_id: string;
  repo_file: string;
  subdir: string;
  filename: string;
  size_gib: number;
  shared: boolean;
}

export interface ImagePresetInfo {
  id: string;
  display_name: string;
  source?: 'builtin' | 'custom';
  media_kind?: MediaKind;
  family: MediaFamily;
  primary_repo_id: string;
  supported_modes: ImageGenMode[];
  max_reference_images?: number;
  default_width: number;
  default_height: number;
  default_steps: number;
  default_cfg: number;
  default_sampler: string;
  default_scheduler: string;
  default_negative_prompt: string;
  recommended_sizes: string[];
  weights_gib: number;
  min_gpu_tier: string;
  t4_risky: boolean;
  blocked_accelerators?: string[];
  accelerator_fit?: 'recommended' | 'compatible' | 'risky' | 'incompatible';
  accelerator_fit_note?: string;
  description: string;
  assets: ImagePresetAssetInfo[];
}

export interface CustomMediaModelRecord {
  id: string;
  display_name: string;
  media_kind: MediaKind;
  family: MediaFamily;
  primary_repo_id: string;
  primary_repo_file: string;
  primary_subdir: string;
  primary_filename: string;
  size_gib: number;
  supported_modes: ImageGenMode[];
  defaults: Record<string, unknown>;
  min_gpu_tier: string;
  description: string;
  owner_id: string | null;
  created_at: number;
  updated_at: number;
}

export interface CreateCustomMediaModelRequest {
  id: string;
  display_name: string;
  media_kind?: 'image';
  family: MediaFamily;
  primary_repo_id: string;
  primary_repo_file: string;
  size_gib?: number;
  supported_modes?: ImageGenMode[];
  default_width?: number;
  default_height?: number;
  default_steps?: number;
  default_cfg?: number;
  default_sampler?: string;
  default_scheduler?: string;
  default_negative_prompt?: string;
  min_gpu_tier?: string;
  description?: string;
}

export type LoraSourceType = 'huggingface' | 'url' | 'upload';

export interface CustomMediaLoraRecord {
  id: string;
  display_name: string;
  family: MediaFamily;
  source_type?: LoraSourceType;
  repo_id: string;
  repo_file: string;
  filename: string;
  source_url?: string | null;
  object_key?: string | null;
  sha256?: string | null;
  size_gib: number;
  default_strength: number;
  compatibility_note: string;
  owner_id: string | null;
  created_at: number;
  updated_at: number;
}

export interface CreateCustomMediaLoraRequest {
  id: string;
  display_name: string;
  family: MediaFamily;
  source_type?: 'huggingface' | 'url';
  repo_id?: string;
  repo_file?: string;
  source_url?: string;
  filename?: string;
  size_gib?: number;
  default_strength?: number;
  compatibility_note?: string;
}

export interface MediaLoraAttachment {
  lora_id: string;
  strength: number;
}

export interface MediaGenerationTaskRecord {
  id: string;
  endpoint_id: string;
  owner_id: string | null;
  media_kind: MediaKind;
  preset_id: string;
  mode: ImageGenMode;
  status: MediaTaskStatus;
  progress_stage: string;
  progress_step: number;
  progress_total: number;
  progress_detail: string;
  prompt: string;
  loras: Array<{ lora_id: string; display_name?: string; strength: number }>;
  active_accelerator: string | null;
  generation_id: string | null;
  error_code: string | null;
  error_message: string | null;
  created_at: number;
  started_at: number | null;
  updated_at: number;
  finished_at: number | null;
}

export interface ImageGenerationAssetRecord {
  index: number;
  object_key: string;
  sha256: string;
  size_bytes: number;
  width: number;
  height: number;
  seed: number;
  url: string;
}

export interface ImageGenerationRecord {
  id: string;
  endpoint_id: string;
  owner_id: string | null;
  preset_id: string;
  mode: ImageGenMode;
  prompt: string;
  negative_prompt: string;
  width: number;
  height: number;
  steps: number;
  cfg: number;
  denoise: number;
  batch_size: number;
  active_accelerator: string | null;
  reference_sha256: string | null;
  reference_sha256s?: string[];
  loras?: Array<{ lora_id: string; display_name?: string; strength: number }>;
  images: ImageGenerationAssetRecord[];
  timings_ms: Record<string, number>;
  created_at: number;
}

export interface EndpointImageGenerationResponse {
  created: number;
  generation_id: string;
  endpoint_id: string;
  preset_id: string;
  mode: ImageGenMode;
  seeds: number[];
  data: Array<{
    url?: string | null;
    b64_json?: string | null;
    seed?: number | null;
    revised_prompt?: string | null;
  }>;
}
export type KvCacheType = 'f16' | 'q8_0' | 'q4_0';
export type VerificationStatus = 'verified' | 'theoretical' | 'risky' | 'incompatible';
export type T4StrategyTier = 'speed' | 'balanced' | 'quality' | 'extreme';

export interface LlamaCppEngineConfig {
  n_gpu_layers?: number;
  parallel_slots?: number;
  batch_size?: number;
  ubatch_size?: number;
  kv_cache_type?: KvCacheType;
  flash_attn?: boolean;
  shard_files?: string[];
  expected_size_bytes?: number;
  expected_sha256?: string;
}

export interface VramBreakdown {
  weights_total_gb: number;
  weights_gpu_gb: number;
  weights_ram_gb?: number;
  kv_cache_gb: number;
  cuda_runtime_gb: number;
  compute_buffer_gb: number;
  safety_margin_gb: number;
  total_vram_gb: number;
  usable_vram_gb: number;
  headroom_gb: number;
  offload_ratio: number;
}

export interface GgufVariantInfo {
  model_file: string;
  quant_type: string;
  total_size_bytes: number;
  size_gb: number;
  shard_count: number;
  shard_files: string[];
  shards_complete: boolean;
  missing_shards: number[];
  sha256: string | null;
  estimated_total_vram_gb: number | null;
  estimated_ram_gb?: number | null;
  headroom_gb: number | null;
  recommended_max_model_len: number | null;
  verification_status: VerificationStatus;
  compatible: boolean;
  note: string | null;
}

export interface AuxiliaryFileInfo {
  path: string;
  kind: 'mmproj' | 'imatrix' | 'adapter' | 'auxiliary';
  size_bytes: number;
}

export interface T4RecommendationProfile {
  tier: T4StrategyTier;
  label: string;
  model_file: string;
  quant_type: string;
  max_model_len: number;
  engine_config: Record<string, unknown>;
  estimated_total_vram_gb: number;
  headroom_gb: number;
  performance_note: string;
  requires_risky_override: boolean;
}

export interface EndpointPreflightFinding {
  code: string;
  message: string;
  suggestion: string | null;
}

export interface AcceleratorPreflightItem {
  accelerator: string;
  usable_vram_gb: number;
  status: 'compatible' | 'risky' | 'incompatible';
  primary_issue_code: string | null;
  primary_issue_message: string | null;
  estimated_total_vram_gb: number | null;
  headroom_gb: number | null;
  recommended_max_model_len: number | null;
  cu_per_hour: number | null;
  estimated_daily_cu: number | null;
}

export interface EndpointPreflightResponse {
  status: 'compatible' | 'warning' | 'incompatible';
  verification_status?: VerificationStatus;
  model_name: string;
  canonical_model_name: string | null;
  capability: 'embedding' | 'rerank' | 'llm';
  accelerator: string;
  requested_engine?: EndpointEngineKind;
  resolved_engine?: string;
  routing_reason?: string | null;
  requested_quantization: string;
  detected_quantization: string | null;
  recommended_quantization: string;
  detected_formats?: string[];
  selected_model_file?: string | null;
  recommended_model_file?: string | null;
  gguf_variants?: GgufVariantInfo[];
  auxiliary_files?: AuxiliaryFileInfo[];
  gguf_architecture?: string | null;
  has_chat_template?: boolean | null;
  params_b: number | null;
  estimated_weights_gb: number | null;
  estimated_total_vram_gb: number | null;
  usable_vram_gb: number;
  vram_breakdown?: VramBreakdown | null;
  native_max_position_embeddings: number | null;
  recommended_max_model_len: number | null;
  recommended_engine_config?: Record<string, unknown> | null;
  t4_recommendations?: T4RecommendationProfile[];
  target_recommendations?: T4RecommendationProfile[];
  accelerator_matrix?: AcceleratorPreflightItem[];
  gated: boolean;
  requires_trust_remote_code: boolean;
  detected_revision: string | null;
  hf_reachable: boolean;
  can_trial_deploy?: boolean;
  blockers: EndpointPreflightFinding[];
  risks?: EndpointPreflightFinding[];
  warnings: EndpointPreflightFinding[];
  oom_suggestions?: string[];
}

export interface ModelEndpointRecord {
  id: string;
  name: string;
  capability: EndpointCapabilityKind;
  engine?: EndpointEngineKind;
  account_id: string;
  model_name: string;
  model_revision: string | null;
  model_file?: string | null;
  quantization: string;
  accelerator: string;
  accelerator_fallback?: AcceleratorTierSpec[];
  hunting_config?: HuntingConfig;
  schedule_config?: StudioScheduleConfig | null;
  studio_managed?: boolean;
  active_accelerator?: string | null;
  active_high_mem?: boolean;
  hunting_started_at?: number | null;
  hunting_attempts?: number;
  next_hunt_at?: number | null;
  hunting_status_detail?: string | null;
  lifecycle_mode?: EndpointLifecycleMode;
  keep_warm_active?: boolean;
  pause_reason?: EndpointPauseReason | null;
  idle_ttl_seconds: number;
  max_session_seconds: number;
  max_daily_cu: number;
  max_model_len?: number | null;
  engine_config?: Record<string, unknown>;
  daily_estimated_cu: number;
  daily_cu_date: string;
  state: 'sleeping' | 'hunting' | 'warming' | 'warm' | 'draining' | 'stopping' | 'error';
  lease_epoch: number;
  provider_runtime_id: string | null;
  session_name: string | null;
  adopted_external?: boolean;
  provider_mode?: string;
  worker_port: number;
  warmed_at: number | null;
  last_invoked_at: number | null;
  last_health_at: number | null;
  last_keepalive_at?: number | null;
  health_failures: number;
  rewake_attempts?: number;
  next_rewake_at?: number | null;
  last_error: string | null;
  created_at: number;
  updated_at: number;
}

export type UserRole = 'admin' | 'member';

export interface UserRecord {
  id: string;
  username: string;
  display_name: string;
  role: UserRole;
  disabled: boolean;
  created_at: number;
  updated_at: number;
  last_login_at: number | null;
}

export interface AuthStatusResponse {
  needs_setup: boolean;
  authenticated: boolean;
  altcha_enabled: boolean;
  transport_secure: boolean;
  setup_requires_token: boolean;
  has_existing_api_keys: boolean;
  allow_insecure_http_auth: boolean;
}

export interface AuthMeResponse {
  user: UserRecord;
  csrf_token: string;
  scopes: string[];
}

export interface AltchaChallengeResponse {
  algorithm: 'SHA-256';
  challenge: string;
  maxnumber: number;
  salt: string;
  signature: string;
}

export type StudioExternalApiRotationReason = 'initial' | 'service_boot' | 'runtime_warm' | 'manual';

export interface StudioExternalApiResponse {
  enabled: boolean;
  rotate_on_deploy: boolean;
  revoke_on_sleep: boolean;
  base_url: string;
  key_active: boolean;
  key_id: string | null;
  key_prefix: string | null;
  plaintext_key: string | null;
  rotated_at: number | null;
  rotation_reason: StudioExternalApiRotationReason | null;
  bound_runtime_id: string | null;
  runtime_configured: boolean;
  runtime_state: ModelEndpointRecord['state'];
  active_accelerator: string | null;
  default_model: string;
}

export interface UpdateStudioExternalApiRequest {
  enabled?: boolean;
  rotate_on_deploy?: boolean;
  revoke_on_sleep?: boolean;
}

export class ApiError extends Error {
  status: number;
  errorCode: string | null;
  fieldErrors: string[];
  isNetworkError: boolean;
  retryAfterSeconds: number | null;

  constructor(
    message: string,
    opts: {
      status: number;
      errorCode?: string | null;
      fieldErrors?: string[];
      isNetworkError?: boolean;
      retryAfterSeconds?: number | null;
    }
  ) {
    super(message);
    this.name = 'ApiError';
    this.status = opts.status;
    this.errorCode = opts.errorCode ?? null;
    this.fieldErrors = opts.fieldErrors ?? [];
    this.isNetworkError = Boolean(opts.isNetworkError);
    this.retryAfterSeconds = opts.retryAfterSeconds ?? null;
  }
}

function isEnUi(): boolean {
  if (typeof document !== 'undefined' && document.documentElement.lang) {
    return document.documentElement.lang.toLowerCase().startsWith('en');
  }
  try {
    return typeof localStorage !== 'undefined' && localStorage.getItem('gpu_boats_locale') === 'en';
  } catch {
    return false;
  }
}

async function parseErrorResponse(resp: Response): Promise<ApiError> {
  const en = isEnUi();
  let message = `HTTP ${resp.status}`;
  let errorCode: string | null = null;
  const fieldErrors: string[] = [];

  if (resp.status === 413) {
    message = en ? 'Request payload exceeds server limit' : '请求体积超过服务端限制';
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
    if (Array.isArray(body.detail) && body.detail.length > 0) {
      for (const item of body.detail) {
        const loc = Array.isArray(item.loc)
          ? item.loc.filter((p) => p !== 'body').join('.')
          : '';
        const msg = item.msg ?? 'invalid value';
        fieldErrors.push(loc ? `${loc}: ${msg}` : msg);
      }
    }
    if (body.message) {
      message = body.error_code ? `${body.error_code}: ${body.message}` : body.message;
    } else if (typeof body.detail === 'string') {
      message = body.detail;
    } else if (fieldErrors.length > 0) {
      errorCode = errorCode ?? 'VALIDATION_ERROR';
      message = en
        ? `Validation failed: ${fieldErrors.join('; ')}`
        : `参数校验失败：${fieldErrors.join('；')}`;
    }
  } catch {
    // non-JSON response body
  }

  const rawRetryAfter = resp.headers.get('Retry-After');
  let retryAfterSeconds: number | null = null;
  if (rawRetryAfter !== null) {
    const trimmed = rawRetryAfter.trim();
    const numeric = Number(trimmed);
    if (trimmed !== '' && Number.isFinite(numeric) && numeric > 0) {
      retryAfterSeconds = Math.ceil(numeric);
    } else {
      const parsedMs = Date.parse(trimmed);
      if (Number.isFinite(parsedMs)) {
        const deltaSec = Math.ceil((parsedMs - Date.now()) / 1000);
        if (deltaSec > 0) {
          retryAfterSeconds = deltaSec;
        }
      }
    }
  }

  return new ApiError(message, {
    status: resp.status,
    errorCode,
    fieldErrors,
    isNetworkError: false,
    retryAfterSeconds,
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

const WRITE_METHODS = new Set(['POST', 'PUT', 'PATCH', 'DELETE']);

export class ApiClient {
  private csrfToken = '';

  setCsrfToken(token: string): void {
    this.csrfToken = token;
  }

  clearCsrfToken(): void {
    this.csrfToken = '';
  }

  /**
   * Centralized same-origin Cookie + CSRF fetch pipeline used across ALL
   * JSON, multipart upload, binary download, and DELETE requests (P2-1, Pi P1-8).
   * Keeps AbortController timeout & external abort listener active until body
   * reading completes so slow/half-open response streams cannot hang forever.
   */
  private async fetchAndRead<T>(
    path: string,
    init: RequestInit | undefined,
    reader: (resp: Response) => Promise<T>,
    opts?: { isMultipart?: boolean; networkErrorMessage?: string; timeoutMs?: number }
  ): Promise<T> {
    const method = (init?.method ?? 'GET').toUpperCase();
    const headers = new Headers(init?.headers);

    if (WRITE_METHODS.has(method) && this.csrfToken && !headers.has('X-CSRF-Token')) {
      headers.set('X-CSRF-Token', this.csrfToken);
    }
    if (!opts?.isMultipart && init?.body && !headers.has('Content-Type')) {
      headers.set('Content-Type', 'application/json');
    }

    const timeoutMs = opts?.timeoutMs ?? 30_000;
    const controller = new AbortController();
    const externalSignal = init?.signal;
    const onExternalAbort = () => controller.abort();
    if (externalSignal) {
      if (externalSignal.aborted) {
        controller.abort();
      } else {
        externalSignal.addEventListener('abort', onExternalAbort, { once: true });
      }
    }
    let timedOut = false;
    const timer =
      timeoutMs > 0
        ? globalThis.setTimeout(() => {
            timedOut = true;
            controller.abort();
          }, timeoutMs)
        : null;

    try {
      let resp: Response;
      try {
        resp = await fetch(path, {
          ...init,
          method,
          headers,
          credentials: 'same-origin',
          signal: controller.signal,
        });
      } catch (err) {
        const en = isEnUi();
        if (timedOut) {
          throw new ApiError(
            en
              ? `Request timed out after ${Math.round(timeoutMs / 1000)}s; please retry`
              : `请求超时（超过 ${Math.round(timeoutMs / 1000)} 秒未响应），请重试`,
            {
              status: 0,
              errorCode: 'REQUEST_TIMEOUT',
              isNetworkError: true,
            }
          );
        }
        throw new ApiError(
          err instanceof Error
            ? `${opts?.networkErrorMessage ?? (en ? 'Cannot reach control plane' : '无法连接控制平面')} (${err.message})`
            : opts?.networkErrorMessage ??
                (en
                  ? 'Cannot reach control plane; verify the service is running'
                  : '无法连接控制平面，请检查服务是否运行'),
          { status: 0, errorCode: 'NETWORK_ERROR', isNetworkError: true }
        );
      }
      if (!resp.ok) {
        throw await parseErrorResponse(resp);
      }
      try {
        return await reader(resp);
      } catch (err) {
        if (err instanceof ApiError) {
          throw err;
        }
        if (timedOut) {
          throw new ApiError(
            isEnUi()
              ? `Response read timed out after ${Math.round(timeoutMs / 1000)}s; please retry`
              : `响应读取超时（超过 ${Math.round(timeoutMs / 1000)} 秒），请重试`,
            {
              status: 0,
              errorCode: 'REQUEST_TIMEOUT',
              isNetworkError: true,
            }
          );
        }
        throw err;
      }
    } finally {
      if (timer !== null) globalThis.clearTimeout(timer);
      if (externalSignal) externalSignal.removeEventListener('abort', onExternalAbort);
    }
  }

  private async rawFetch(
    path: string,
    init?: RequestInit,
    opts?: { isMultipart?: boolean; networkErrorMessage?: string; timeoutMs?: number }
  ): Promise<Response> {
    return this.fetchAndRead(path, init, async (resp) => resp, opts);
  }

  private async requestWithResponse<T>(
    path: string,
    init?: RequestInit,
    opts?: { timeoutMs?: number }
  ): Promise<{ data: T; headers: Headers }> {
    return this.fetchAndRead(
      path,
      init,
      async (resp) => {
        try {
          return { data: (await resp.json()) as T, headers: resp.headers };
        } catch (err) {
          if (err instanceof DOMException && err.name === 'AbortError') {
            throw err;
          }
          throw new ApiError(
            isEnUi() ? 'Server returned a non-JSON response' : '服务端返回非 JSON 响应',
            {
              status: resp.status,
              errorCode: 'INVALID_RESPONSE',
            }
          );
        }
      },
      opts
    );
  }

  private async request<T>(
    path: string,
    init?: RequestInit,
    opts?: { timeoutMs?: number }
  ): Promise<T> {
    const { data } = await this.requestWithResponse<T>(path, init, opts);
    return data;
  }

  // --- Web Authentication & ALTCHA ---

  getAuthStatus(): Promise<AuthStatusResponse> {
    return this.request('/api/v1/auth/status');
  }

  getAuthChallenge(username?: string): Promise<AltchaChallengeResponse> {
    const qs = username && username.trim() ? `?username=${encodeURIComponent(username.trim())}` : '';
    return this.request(`/api/v1/auth/challenge${qs}`);
  }

  async setupAdmin(body: {
    username: string;
    display_name: string;
    password: string;
    setup_token?: string;
    altcha_payload?: string;
  }): Promise<AuthMeResponse> {
    const me = await this.request<AuthMeResponse>('/api/v1/auth/setup', {
      method: 'POST',
      body: JSON.stringify(body),
    });
    this.setCsrfToken(me.csrf_token);
    return me;
  }

  async login(body: {
    username: string;
    password: string;
    remember_me: boolean;
    altcha_payload?: string;
  }): Promise<AuthMeResponse> {
    const me = await this.request<AuthMeResponse>('/api/v1/auth/login', {
      method: 'POST',
      body: JSON.stringify(body),
    });
    this.setCsrfToken(me.csrf_token);
    return me;
  }

  async getMe(): Promise<AuthMeResponse> {
    const me = await this.request<AuthMeResponse>('/api/v1/auth/me');
    this.setCsrfToken(me.csrf_token);
    return me;
  }

  async logout(): Promise<void> {
    await this.rawFetch('/api/v1/auth/logout', { method: 'POST' });
    this.clearCsrfToken();
  }

  async logoutAll(): Promise<{ revoked_sessions: number }> {
    const res = await this.request<{ revoked_sessions: number }>('/api/v1/auth/logout-all', {
      method: 'POST',
    });
    this.clearCsrfToken();
    return res;
  }

  async changePassword(currentPassword: string, newPassword: string): Promise<AuthMeResponse> {
    const me = await this.request<AuthMeResponse>('/api/v1/auth/change-password', {
      method: 'POST',
      body: JSON.stringify({
        current_password: currentPassword,
        new_password: newPassword,
      }),
    });
    this.setCsrfToken(me.csrf_token);
    return me;
  }

  // --- Team Users (Admin Only) ---

  listUsers(): Promise<UserRecord[]> {
    return this.request('/api/v1/users');
  }

  createUser(body: {
    username: string;
    display_name: string;
    password: string;
    role: UserRole;
  }): Promise<UserRecord> {
    return this.request('/api/v1/users', {
      method: 'POST',
      body: JSON.stringify(body),
    });
  }

  updateUser(
    userId: string,
    body: { display_name?: string; role?: UserRole; disabled?: boolean }
  ): Promise<UserRecord> {
    return this.request(`/api/v1/users/${encodeURIComponent(userId)}`, {
      method: 'PATCH',
      body: JSON.stringify(body),
    });
  }

  resetUserPassword(userId: string, newPassword: string): Promise<UserRecord> {
    return this.request(`/api/v1/users/${encodeURIComponent(userId)}/reset-password`, {
      method: 'POST',
      body: JSON.stringify({ new_password: newPassword }),
    });
  }

  // --- Core Control Plane APIs ---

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

  updateAccountProxy(
    accountId: string,
    assignProxyUrl: string | null
  ): Promise<AccountRecord> {
    return this.request(`/api/v1/accounts/${encodeURIComponent(accountId)}/proxy`, {
      method: 'PATCH',
      body: JSON.stringify({ assign_proxy_url: assignProxyUrl }),
    });
  }

  listAccountRemoteSessions(
    accountId: string,
    opts?: { endpointId?: string }
  ): Promise<RemoteSessionInfo[]> {
    const qs = opts?.endpointId
      ? `?endpoint_id=${encodeURIComponent(opts.endpointId)}`
      : '';
    return this.request(
      `/api/v1/accounts/${encodeURIComponent(accountId)}/remote-sessions${qs}`,
      undefined,
      { timeoutMs: 35_000 }
    );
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
    const rawTotal = headers.get('X-Total-Count');
    const headerTotal =
      rawTotal !== null && rawTotal.trim() !== '' ? Number(rawTotal) : Number.NaN;
    const total = Number.isFinite(headerTotal) && headerTotal >= 0 ? headerTotal : data.length;
    return { items: data, total, limit, offset };
  }

  getJob(jobId: string): Promise<JobRecord> {
    return this.request(`/api/v1/jobs/${encodeURIComponent(jobId)}`);
  }

  cancelJob(jobId: string): Promise<JobRecord | JobCancelResponse> {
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
    return this.fetchAndRead(
      '/api/v1/uploads',
      { method: 'POST', body: form },
      async (resp) => (await resp.json()) as ArtifactRecord,
      {
        isMultipart: true,
        networkErrorMessage: isEnUi() ? 'Upload failed' : '上传失败',
        timeoutMs: 120_000,
      }
    );
  }

  async downloadArtifact(artifactId: string, filename: string): Promise<void> {
    const blob = await this.fetchAndRead(
      `/api/v1/artifacts/${encodeURIComponent(artifactId)}/download`,
      { method: 'GET' },
      (resp) => resp.blob(),
      {
        networkErrorMessage: isEnUi() ? 'Download failed' : '下载失败',
        timeoutMs: 180_000,
      }
    );
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    // Defer object URL revocation so browsers finish initiating the download cleanly (Pi P2-14)
    globalThis.setTimeout(() => {
      URL.revokeObjectURL(url);
    }, 60_000);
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
    await this.rawFetch(`/api/v1/webhooks/${encodeURIComponent(webhookId)}`, {
      method: 'DELETE',
    });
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

  // --- Scale-to-Zero & Always-On Model Endpoints ---

  preflightEndpoint(body: {
    model_name: string;
    model_revision?: string | null;
    model_file?: string | null;
    capability: EndpointCapabilityKind;
    accelerator: string;
    candidate_accelerators?: string[] | null;
    quantization?: string;
    engine?: EndpointEngineKind;
    max_model_len?: number | null;
    engine_config?: Record<string, unknown> | null;
    fetch_hf?: boolean;
  }): Promise<EndpointPreflightResponse> {
    return this.request(
      '/api/v1/endpoints/preflight',
      {
        method: 'POST',
        body: JSON.stringify(body),
      },
      { timeoutMs: 20_000 }
    );
  }

  listEndpoints(): Promise<ModelEndpointRecord[]> {
    return this.request('/api/v1/endpoints');
  }

  createEndpoint(body: {
    id: string;
    name: string;
    capability: EndpointCapabilityKind;
    engine?: EndpointEngineKind;
    account_id: string;
    model_name: string;
    model_revision?: string | null;
    model_file?: string | null;
    quantization: string;
    accelerator: string;
    accelerator_fallback?: AcceleratorTierSpec[] | null;
    hunting_config?: Partial<HuntingConfig> | null;
    schedule_config?: StudioScheduleConfig | null;
    lifecycle_mode?: EndpointLifecycleMode;
    idle_ttl_seconds: number;
    max_session_seconds: number;
    max_daily_cu: number;
    max_model_len?: number | null;
    engine_config?: Record<string, unknown> | null;
    allow_risky_deploy?: boolean;
  }): Promise<ModelEndpointRecord> {
    return this.request('/api/v1/endpoints', {
      method: 'POST',
      body: JSON.stringify(body),
    });
  }

  updateEndpoint(
    endpointId: string,
    body: {
      name?: string;
      lifecycle_mode?: EndpointLifecycleMode;
      keep_warm_active?: boolean;
      idle_ttl_seconds?: number;
      max_session_seconds?: number;
      max_daily_cu?: number;
      model_name?: string;
      model_revision?: string | null;
      model_file?: string | null;
      quantization?: string;
      accelerator?: string;
      accelerator_fallback?: AcceleratorTierSpec[] | null;
      hunting_config?: Partial<HuntingConfig> | null;
      schedule_config?: StudioScheduleConfig | null;
      engine?: EndpointEngineKind;
      max_model_len?: number | null;
      engine_config?: Record<string, unknown> | null;
      allow_risky_deploy?: boolean;
    }
  ): Promise<ModelEndpointRecord> {
    return this.request(`/api/v1/endpoints/${encodeURIComponent(endpointId)}`, {
      method: 'PATCH',
      body: JSON.stringify(body),
    });
  }

  async deleteEndpoint(endpointId: string): Promise<void> {
    await this.rawFetch(`/api/v1/endpoints/${encodeURIComponent(endpointId)}`, {
      method: 'DELETE',
    });
  }

  wakeEndpoint(
    endpointId: string,
    opts?: { wait?: boolean }
  ): Promise<ModelEndpointRecord> {
    const qs = opts?.wait === false ? '?wait=false' : '';
    return this.request(
      `/api/v1/endpoints/${encodeURIComponent(endpointId)}/wake${qs}`,
      { method: 'POST' },
      { timeoutMs: opts?.wait === false ? 30_000 : 240_000 }
    );
  }

  getEndpointLogs(
    endpointId: string,
    opts?: { tail?: number; refreshRemote?: boolean }
  ): Promise<EndpointRuntimeLogsResponse> {
    const q = new URLSearchParams();
    if (opts?.tail) q.set('tail', String(opts.tail));
    if (opts?.refreshRemote) q.set('refresh_remote', 'true');
    const qs = q.toString();
    return this.request(
      `/api/v1/endpoints/${encodeURIComponent(endpointId)}/logs${qs ? `?${qs}` : ''}`,
      undefined,
      { timeoutMs: opts?.refreshRemote ? 35_000 : 15_000 }
    );
  }

  adoptEndpoint(
    endpointId: string,
    remoteEndpointId: string,
    opts?: { wait?: boolean }
  ): Promise<ModelEndpointRecord> {
    const qs = opts?.wait ? '?wait=true' : '?wait=false';
    return this.request(
      `/api/v1/endpoints/${encodeURIComponent(endpointId)}/adopt${qs}`,
      {
        method: 'POST',
        body: JSON.stringify({ remote_endpoint_id: remoteEndpointId }),
      },
      { timeoutMs: opts?.wait ? 240_000 : 35_000 }
    );
  }

  sleepEndpoint(
    endpointId: string,
    opts?: { detachOnly?: boolean }
  ): Promise<ModelEndpointRecord> {
    const qs = opts?.detachOnly ? '?detach_only=true' : '';
    return this.request(
      `/api/v1/endpoints/${encodeURIComponent(endpointId)}/sleep${qs}`,
      { method: 'POST' },
      { timeoutMs: 120_000 }
    );
  }

  acknowledgeEndpointStopped(
    endpointId: string,
    note = 'Verified absent in cloud console'
  ): Promise<ModelEndpointRecord> {
    return this.request(
      `/api/v1/endpoints/${encodeURIComponent(endpointId)}/acknowledge-stopped?note=${encodeURIComponent(note)}`,
      { method: 'POST' },
      { timeoutMs: 60_000 }
    );
  }

  invokeEndpointEmbeddings(
    endpointId: string,
    input: string | string[]
  ): Promise<{
    object: string;
    model: string;
    data: Array<{ index: number; embedding: number[] }>;
    usage: Record<string, number>;
  }> {
    return this.request(
      `/api/v1/endpoints/${encodeURIComponent(endpointId)}/embeddings`,
      {
        method: 'POST',
        body: JSON.stringify({ input, normalize: true, wait: true }),
      },
      { timeoutMs: 240_000 }
    );
  }

  invokeEndpointRerank(
    endpointId: string,
    query: string,
    documents: string[],
    topN?: number
  ): Promise<{
    model: string;
    results: Array<{
      index: number;
      relevance_score: number;
      document?: { text: string } | null;
    }>;
  }> {
    return this.request(
      `/api/v1/endpoints/${encodeURIComponent(endpointId)}/rerank`,
      {
        method: 'POST',
        body: JSON.stringify({
          query,
          documents,
          top_n: topN,
          return_documents: true,
          wait: true,
        }),
      },
      { timeoutMs: 240_000 }
    );
  }

  invokeEndpointChat(
    endpointId: string,
    prompt: string,
    maxTokens = 1024,
    opts?: { enableThinking?: boolean }
  ): Promise<{
    id: string;
    object: string;
    created: number;
    model: string;
    choices: Array<{
      index: number;
      message: {
        role: string;
        content: string;
        reasoning_content?: string | null;
      };
      finish_reason?: string | null;
    }>;
    usage: Record<string, unknown>;
  }> {
    const body: Record<string, unknown> = {
      messages: [{ role: 'user', content: prompt }],
      max_tokens: maxTokens,
      temperature: 0.7,
      wait: true,
    };
    if (opts?.enableThinking !== undefined) {
      body.enable_thinking = opts.enableThinking;
    }
    return this.request(
      `/api/v1/endpoints/${encodeURIComponent(endpointId)}/chat/completions`,
      {
        method: 'POST',
        body: JSON.stringify(body),
      },
      { timeoutMs: 240_000 }
    );
  }

  // --- Image / Media Studio & OpenAI-Compatible Image APIs ---

  listImagePresets(accelerator?: string): Promise<ImagePresetInfo[]> {
    const qs = accelerator ? `?accelerator=${encodeURIComponent(accelerator)}` : '';
    return this.request(`/api/v1/image-presets${qs}`);
  }

  listMediaStudioModels(accelerator?: string): Promise<ImagePresetInfo[]> {
    const qs = accelerator ? `?accelerator=${encodeURIComponent(accelerator)}` : '';
    return this.request(`/api/v1/media-studio/models${qs}`);
  }

  createCustomMediaModel(body: CreateCustomMediaModelRequest): Promise<CustomMediaModelRecord> {
    return this.request('/api/v1/media-studio/models', {
      method: 'POST',
      body: JSON.stringify(body),
    });
  }

  async deleteCustomMediaModel(modelId: string): Promise<void> {
    await this.rawFetch(`/api/v1/media-studio/models/${encodeURIComponent(modelId)}`, {
      method: 'DELETE',
    });
  }

  listCustomMediaLoras(family?: MediaFamily): Promise<CustomMediaLoraRecord[]> {
    const qs = family ? `?family=${encodeURIComponent(family)}` : '';
    return this.request(`/api/v1/media-studio/loras${qs}`);
  }

  createCustomMediaLora(body: CreateCustomMediaLoraRequest): Promise<CustomMediaLoraRecord> {
    return this.request('/api/v1/media-studio/loras', {
      method: 'POST',
      body: JSON.stringify(body),
    });
  }

  async uploadCustomMediaLora(form: FormData): Promise<CustomMediaLoraRecord> {
    const resp = await this.rawFetch(
      '/api/v1/media-studio/loras/upload',
      {
        method: 'POST',
        body: form,
      },
      { isMultipart: true, timeoutMs: 600_000 }
    );
    return (await resp.json()) as CustomMediaLoraRecord;
  }

  async deleteCustomMediaLora(loraId: string): Promise<void> {
    await this.rawFetch(`/api/v1/media-studio/loras/${encodeURIComponent(loraId)}`, {
      method: 'DELETE',
    });
  }

  getMediaStudioRuntime(): Promise<MediaStudioRuntimeResponse> {
    return this.request('/api/v1/media-studio/runtime');
  }

  getMediaStudioRuntimeLogs(opts?: {
    tail?: number;
    refreshRemote?: boolean;
  }): Promise<MediaStudioRuntimeLogsResponse> {
    const q = new URLSearchParams();
    if (opts?.tail) q.set('tail', String(opts.tail));
    if (opts?.refreshRemote) q.set('refresh_remote', 'true');
    const qs = q.toString();
    return this.request(
      `/api/v1/media-studio/runtime/logs${qs ? `?${qs}` : ''}`,
      undefined,
      { timeoutMs: opts?.refreshRemote ? 35_000 : 15_000 }
    );
  }

  getTelegramNotificationConfig(): Promise<TelegramNotificationConfig> {
    return this.request('/api/v1/notifications/telegram');
  }

  updateTelegramNotificationConfig(
    body: UpdateTelegramNotificationRequest
  ): Promise<TelegramNotificationConfig> {
    return this.request('/api/v1/notifications/telegram', {
      method: 'PUT',
      body: JSON.stringify(body),
    });
  }

  testTelegramNotification(): Promise<TelegramTestResponse> {
    return this.request(
      '/api/v1/notifications/telegram/test',
      { method: 'POST' },
      { timeoutMs: 20_000 }
    );
  }

  upsertMediaStudioRuntime(
    body: UpsertMediaStudioRuntimeRequest
  ): Promise<MediaStudioRuntimeResponse> {
    return this.request('/api/v1/media-studio/runtime', {
      method: 'PUT',
      body: JSON.stringify(body),
    });
  }

  wakeMediaStudioRuntime(): Promise<MediaStudioRuntimeResponse> {
    return this.request(
      '/api/v1/media-studio/runtime/wake',
      { method: 'POST' },
      { timeoutMs: 240_000 }
    );
  }

  adoptMediaStudioRuntime(
    remoteEndpointId: string,
    opts?: { wait?: boolean }
  ): Promise<MediaStudioRuntimeResponse> {
    const qs = opts?.wait ? '?wait=true' : '?wait=false';
    return this.request(
      `/api/v1/media-studio/runtime/adopt${qs}`,
      {
        method: 'POST',
        body: JSON.stringify({ remote_endpoint_id: remoteEndpointId }),
      },
      { timeoutMs: opts?.wait ? 240_000 : 35_000 }
    );
  }

  sleepMediaStudioRuntime(opts?: { detachOnly?: boolean }): Promise<MediaStudioRuntimeResponse> {
    const qs = opts?.detachOnly ? '?detach_only=true' : '';
    return this.request(
      `/api/v1/media-studio/runtime/sleep${qs}`,
      { method: 'POST' },
      { timeoutMs: 120_000 }
    );
  }

  getStudioExternalApi(opts?: { reveal?: boolean }): Promise<StudioExternalApiResponse> {
    const qs = opts?.reveal ? '?reveal=true' : '';
    return this.request(`/api/v1/media-studio/external-api${qs}`);
  }

  updateStudioExternalApi(
    body: UpdateStudioExternalApiRequest,
    opts?: { reveal?: boolean }
  ): Promise<StudioExternalApiResponse> {
    const qs = opts?.reveal ? '?reveal=true' : '';
    return this.request(`/api/v1/media-studio/external-api${qs}`, {
      method: 'PUT',
      body: JSON.stringify(body),
    });
  }

  rotateStudioExternalApiKey(): Promise<StudioExternalApiResponse> {
    return this.request('/api/v1/media-studio/external-api/rotate', {
      method: 'POST',
    });
  }

  submitMediaStudioRuntimeTaskJson(body: {
    model?: string;
    prompt: string;
    negative_prompt?: string;
    n?: number;
    size?: string;
    width?: number;
    height?: number;
    steps?: number;
    cfg?: number;
    seed?: number;
    loras?: MediaLoraAttachment[];
    expand_prompt?: boolean;
  }): Promise<MediaGenerationTaskRecord> {
    return this.request('/api/v1/media-studio/tasks', {
      method: 'POST',
      body: JSON.stringify(body),
    });
  }

  async submitMediaStudioRuntimeTaskForm(form: FormData): Promise<MediaGenerationTaskRecord> {
    const resp = await this.rawFetch(
      '/api/v1/media-studio/tasks',
      {
        method: 'POST',
        body: form,
      },
      { isMultipart: true, timeoutMs: 120_000 }
    );
    return (await resp.json()) as MediaGenerationTaskRecord;
  }

  submitMediaStudioTaskJson(
    endpointId: string,
    body: {
      model?: string;
      prompt: string;
      negative_prompt?: string;
      n?: number;
      size?: string;
      width?: number;
      height?: number;
      steps?: number;
      cfg?: number;
      seed?: number;
      loras?: MediaLoraAttachment[];
      expand_prompt?: boolean;
    }
  ): Promise<MediaGenerationTaskRecord> {
    return this.request(`/api/v1/endpoints/${encodeURIComponent(endpointId)}/studio/tasks`, {
      method: 'POST',
      body: JSON.stringify(body),
    });
  }

  async submitMediaStudioTaskForm(
    endpointId: string,
    form: FormData
  ): Promise<MediaGenerationTaskRecord> {
    const resp = await this.rawFetch(
      `/api/v1/endpoints/${encodeURIComponent(endpointId)}/studio/tasks`,
      {
        method: 'POST',
        body: form,
      },
      { isMultipart: true, timeoutMs: 120_000 }
    );
    return (await resp.json()) as MediaGenerationTaskRecord;
  }

  listMediaStudioTasks(params?: {
    endpoint_id?: string;
    active_only?: boolean;
    limit?: number;
    offset?: number;
  }): Promise<MediaGenerationTaskRecord[]> {
    const qs = new URLSearchParams();
    if (params?.endpoint_id) qs.set('endpoint_id', params.endpoint_id);
    if (params?.active_only) qs.set('active_only', 'true');
    if (params?.limit) qs.set('limit', String(params.limit));
    if (params?.offset) qs.set('offset', String(params.offset));
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    return this.request(`/api/v1/media-studio/tasks${suffix}`);
  }

  getMediaStudioTask(taskId: string): Promise<MediaGenerationTaskRecord> {
    return this.request(`/api/v1/media-studio/tasks/${encodeURIComponent(taskId)}`);
  }

  cancelMediaStudioTask(taskId: string): Promise<MediaGenerationTaskRecord> {
    return this.request(`/api/v1/media-studio/tasks/${encodeURIComponent(taskId)}/cancel`, {
      method: 'POST',
    });
  }

  invokeEndpointImageGeneration(
    endpointId: string,
    body: {
      model?: string;
      prompt: string;
      negative_prompt?: string;
      n?: number;
      size?: string;
      width?: number;
      height?: number;
      steps?: number;
      cfg?: number;
      seed?: number;
      loras?: MediaLoraAttachment[];
      response_format?: 'url' | 'b64_json';
      wait?: boolean;
    }
  ): Promise<EndpointImageGenerationResponse> {
    return this.request(
      `/api/v1/endpoints/${encodeURIComponent(endpointId)}/images/generations`,
      {
        method: 'POST',
        body: JSON.stringify(body),
      },
      { timeoutMs: 600_000 }
    );
  }

  async invokeEndpointImageEdit(
    endpointId: string,
    form: FormData
  ): Promise<EndpointImageGenerationResponse> {
    const resp = await this.rawFetch(
      `/api/v1/endpoints/${encodeURIComponent(endpointId)}/images/edits`,
      {
        method: 'POST',
        body: form,
      },
      { isMultipart: true, timeoutMs: 600_000 }
    );
    return (await resp.json()) as EndpointImageGenerationResponse;
  }

  listImageStudioGenerations(params?: {
    endpoint_id?: string;
    preset_id?: string;
    mode?: ImageGenMode;
    limit?: number;
    offset?: number;
  }): Promise<ImageGenerationRecord[]> {
    const qs = new URLSearchParams();
    if (params?.endpoint_id) qs.set('endpoint_id', params.endpoint_id);
    if (params?.preset_id) qs.set('preset_id', params.preset_id);
    if (params?.mode) qs.set('mode', params.mode);
    if (params?.limit) qs.set('limit', String(params.limit));
    if (params?.offset) qs.set('offset', String(params.offset));
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    return this.request(`/api/v1/image-studio/generations${suffix}`);
  }

  async fetchImageStudioAssetBlob(urlPath: string, signal?: AbortSignal): Promise<Blob> {
    const resp = await this.rawFetch(
      urlPath,
      { method: 'GET', signal },
      { timeoutMs: 60_000 }
    );
    return await resp.blob();
  }

  async deleteImageStudioGeneration(generationId: string): Promise<void> {
    await this.rawFetch(`/api/v1/image-studio/generations/${encodeURIComponent(generationId)}`, {
      method: 'DELETE',
    });
  }
}

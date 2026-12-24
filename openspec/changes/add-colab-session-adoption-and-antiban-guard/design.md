# Design

## Context

See `proposal.md` for motivation and incident background (`googlecolab/colabtools#6523`, `#6519`, `#6510`; `google-colab-cli#273`, `#282`, `#292`).

Key constraints grounded in the existing codebase and `AGENTS.md`:
- Single-writer Control Plane (`Granian --workers 1` + `flock` + `aiosqlite` WAL); all cursors must be explicitly closed before `commit()`, and no f-string SQL is permitted.
- All REST API, CLI, and MCP operations must route through `ControlPlaneServices` (`src/gpu_boats/services.py`) and `EndpointManager` (`src/gpu_boats/endpoints.py`).
- Subprocesses must use `asyncio.create_subprocess_exec(..., start_new_session=True)` with `LogSanitizer` applied prior to disk writes.
- OAuth tokens and any secrets (including proxy URLs that may embed credentials) must live exclusively in AES-256-GCM `CredentialVault` — never in SQLite, logs, or API responses.
- `google-colab-cli 0.8.1` (`colab_cli/common.py:115-126`) automatically refreshes `runtimeProxyInfo` (`token`, `url`, `token_expires_at`) via `list_assignments()` whenever a `sessions.json` entry has `token_expires_at: null`.
- `gpu_boats/providers/parsers.py:parse_sessions()` already parses browser-created external assignments printed as `[?] <endpoint_id> | Hardware: <hw> | Shape: <shape>` into `RemoteSession(local_name=None, ...)`.

## Goals / Non-Goals

**Goals:**
- Allow zero-`assign` adoption of browser-allocated Colab GPU runtimes for both Model Endpoints and Image Studio with full hardware/VRAM preflight, automatic context capping, and unified lifecycle/CU metering.
- Prevent account bans from automated Colab hunting via deterministic anti-abuse detection (`outcome: 5`, fast `<3s` 503, `412`), cross-endpoint persistent sliding-window `assign` caps (`10/hr`, `40/24h`, `30s` spacing), conservative jittered backoff floors (`>= 60s`), and immediate Telegram alerting.
- Support optional Vault-encrypted per-account Colab egress proxies (`assign_proxy_url`) without leaking credentials to DB or logs.
- Keep `MockProvider` deterministic and zero-real-GPU in all automated tests.

**Non-Goals:**
- Browser automation (Playwright/Puppeteer/userscripts) to click Connect or bypass Google anti-bot/CAPTCHA dialogs (explicitly forbidden).
- Implementing Google Colab's unreleased `v1beta/runtimes` creation path before `google-colab-cli` ships official support.
- Multi-account GPU load balancing or cross-account hunting migration.

## Decisions

### 1. Zero-Token Session Adoption via `sessions.json` Stub + `colab-cli` Auto-Refresh
- **Choice**: Add `ColabProvider.adopt_runtime(account_id, session_name, remote_endpoint_id, accelerator, high_mem)` which verifies the target `remote_endpoint_id` via read-only `list_sessions()` and atomically writes a lightweight `SessionState` entry to `$HOME/.config/colab-cli/sessions.json` under the matching `sessions.json.lock` (`filelock.ReadWriteLock`, matching `colab_cli/state.py`):
  ```json
  {
    "name": "<session_name>",
    "token": "",
    "url": "",
    "endpoint": "<remote_endpoint_id>",
    "token_expires_at": null,
    "variant": "GPU",
    "accelerator": "<accelerator>",
    "machine_shape": "HIGH_RAM" | "STANDARD"
  }
  ```
- **Why**: `google-colab-cli 0.8.1`'s `get_session()` detects `token_expires_at is None`, calls `list_assignments()`, populates the live `runtimeProxyInfo` token and URL, and saves it back inside the CLI's own isolated context. GPU.Boats never reads, touches, or stores raw Colab proxy tokens, and all subsequent `upload`, `execute_script`, `keepalive`, and `stop_runtime` calls work identically to CLI-created runtimes.
- **Alternative Considered**: Calling `/tun/m/assignments` directly via `httpx` from GPU.Boats using decrypted OAuth tokens. Rejected because it would bypass `google-colab-cli`, require re-implementing OAuth refresh and XSRF handshakes, and increase secret exposure surface.
- **MockProvider Support**: Implement `MockProvider.list_sessions()` + `register_external_session()` + `adopt_runtime()` so full adoption, exclusivity, VRAM check, rollback, and detach flows are unit-tested without real GPUs.

### 2. Managed Release Default + Explicit `detach_only=true` Sleep Mode
- **Choice**: Add `adopted_external: bool = False` column on `model_endpoints` (informational/UI badge + rollback nuance) and optional `detach_only: bool = False` parameter to `EndpointManager.sleep_endpoint()` / `POST /api/v1/endpoints/{id}/sleep` (and Studio sleep).
  - Default `detach_only=False` (including idle TTL, daily/monthly budget, kill switch, and normal manual sleep): runs existing `_stop_and_verify_runtime()` (`colab stop`), preventing accidental CU drain if the user closed the browser tab.
  - Explicit `detach_only=True`: drains in-flight inference, accrues CU up to detach time, sends a short remote cleanup script (via `execute_script`) that reads `/content/.gpuboats_ep_pid` / `worker_port` and kills the GPU.Boats worker process group (`SIGTERM` → `SIGKILL`) and removes `.gpuboats_ep_token`, removes ONLY the local alias from `sessions.json` (`ColabProvider.detach_session_alias()`), deletes the Vault worker token, and transitions the endpoint to `sleeping` (`pause_reason="manual"`) **without** calling `colab stop`.
  - If bootstrap fails on an adopted runtime (`adopt_endpoint`), run worker-only cleanup + alias removal rather than unassigning the user's browser VM, so a bad model config or transient HF download error does not destroy a hard-to-get GPU.
- **Alternative Considered**: Defaulting adopted sessions to `detach_only=True`. Rejected by user decision (Option A) because forgotten browser sessions would continue burning CU indefinitely.

### 3. Anti-Abuse Detection via `colab.log` Byte-Offset Delta + Fast-503 Counter + `412` Halt
- **Choice**: Introduce `ProviderAbuseGuardError(RuntimeError)` in `providers/base.py` with structured `reason` (`"outcome_5"`, `"fast_503"`, `"too_many_assignments"`).
  - In `ColabProvider.create_runtime()`:
    1. Measure `colab.log` size (`$HOME/.config/colab-cli/colab.log`) before invoking `colab new` and record `t0 = time.monotonic()`.
    2. If `colab new` exits non-zero, compute `elapsed = time.monotonic() - t0` and read ONLY the delta bytes `[prev_size : prev_size + 65536]` from `colab.log` (never writing raw bytes anywhere; run through `LogSanitizer` if extracting a short diagnostic summary).
    3. Match `r'"outcome"\s*:\s*5\b'` or `"suspected abusive"` or `"account has been blocked"` in the delta or stderr → raise `ProviderAbuseGuardError(..., reason="outcome_5")`.
    4. Match `TooManyAssignmentsError` / `HTTP 412` / `412 Precondition Failed` → raise `ProviderAbuseGuardError(..., reason="too_many_assignments")`.
    5. Track per-account consecutive fast-503 count (`elapsed < 3.0s` AND HTTP 503): on `count >= 2`, raise `ProviderAbuseGuardError(..., reason="fast_503")`; reset counter to `0` on any successful create or normal slow (`>= 3.0s`) 503.
- **Account-Wide Halt**: When `EndpointManager` catches `ProviderAbuseGuardError` (`outcome_5` or `fast_503`), it cancels and pauses **all** `hunting` / `self-healing` endpoints belonging to that `account_id` with `pause_reason="anti_abuse_guard"` (new `EndpointPauseReason` literal) and emits state changes so `TelegramNotifier` immediately dispatches a high-priority anti-abuse alert (bypassing normal quiet suppression when `notify_on_error=True`).
- **Alternative Considered**: Only parsing `colab new` stderr. Rejected because `google-colab-cli 0.8.1` strips the JSON `{"outcome": 5}` body and prints the exact same generic `HTTP 503` message on stderr (`colabtools#6523`).

### 4. Persistent Account-Level Sliding-Window `assign` Rate Limiter
- **Choice**: Add an idempotent SQLite table `account_assign_events(id INTEGER PRIMARY KEY AUTOINCREMENT, account_id TEXT NOT NULL, endpoint_id TEXT, accelerator TEXT NOT NULL, outcome TEXT NOT NULL, created_at INTEGER NOT NULL)` with index `(account_id, created_at)` and automatic pruning of rows older than 48 hours.
- **Defaults** (configurable via `Settings` env vars for testability and tuning):
  - `colab_assign_limit_1h: int = 10`
  - `colab_assign_limit_24h: int = 40`
  - `colab_assign_min_spacing_seconds: int = 30`
- **Atomicity**: Before every `create_runtime` call on a Colab account, `Storage.atomic_try_record_assign_attempt()` checks the 1h count, 24h count, and latest timestamp in a single write transaction; if allowed, inserts the event row; if exceeded, returns the exact next-available timestamp so `EndpointManager` pauses hunting with `pause_reason="hunt_rate_limited"` (or waits out the short 30s cross-endpoint spacing if under the 1h/24h cap and within deadline).
- **Safer Hunting Floors & Legacy Clamping**:
  - Update `HuntingConfig` defaults to `inter_tier_cooldown_seconds=15` (`ge=10, le=120`) and `round_backoff_seconds=[90, 180, 300, 600]` (each `60..3600`).
  - Add a runtime clamping helper `_effective_hunting_config(ep)` (used on DB read/deserialization and inside hunting loops) that clamps legacy rows (`< 60s` backoff → `60s`, `< 10s` inter-tier → `10s`) instead of raising Pydantic `ValidationError` on existing SQLite rows.
  - Apply deterministic-bounded ±20% random jitter (`random.uniform(0.8, 1.2)`) to each hunting round sleep (scaled by `self._hunting_sleep_scale` so tests remain fast).

### 5. Vault-Encrypted Per-Account Egress Proxy
- **Choice**: Store `{"assign_proxy_url": "<url>"}` in `CredentialVault` under namespace `"colab_egress_proxy"` using existing `save_account_secret_json` / `load_account_secret_json` / `delete_account_secret_json`.
- **Masking Helper**: Parse with `urllib.parse.urlsplit`; allow only `http`, `https`, `socks5`, `socks5h`, non-empty hostname, valid optional port, zero control chars/whitespace. Return `assign_proxy_hint = f"{scheme}://{host}:{port}"` (never including `username` or `password`).
- **Injection**: In `ColabProvider._run_cli()`, if an account has a configured egress proxy, inject `HTTPS_PROXY`, `HTTP_PROXY`, `ALL_PROXY`, `https_proxy`, `http_proxy`, `all_proxy` into subprocess `env` and add the raw URL + password (if present) to `LogSanitizer(extra_secrets=...)`.

### 6. Coexistence of Browser Sessions with Hunting & Reclamation Checks
- **Choice**:
  - During `hunting` round-miss checks (`endpoints.py:4425-4435`): `attempted_session_names` are named `ep-<hash>-<hex>`. Because `colab new` only ever creates named sessions in `sessions.json`, if `create_runtime` confirmed `confirmed_no_runtime=True` (HTTP 503) and no session matches `attempted_session_names`, an unrelated `local_name=None` browser session on the account MUST NOT raise `"Untracked unnamed remote session"` or freeze the account.
  - During `_stop_and_verify_runtime(..., allow_reclaimed_absence=True)`: when `ep.provider_runtime_id` is explicitly known (always true for warm/adopted endpoints), absence is confirmed as soon as no remote session matches `ep.provider_runtime_id` or `ep.session_name` — ignoring unrelated `local_name=None` sessions with distinct `endpoint_id`s. When `ep.provider_runtime_id` is `None` (uncertain failed create), keep the strict fail-closed check on unnamed sessions.

## Risks / Trade-offs

- **[Risk] `colab.log` grows unbounded or gets rotated/truncated externally** → Mitigation: Read only bounded `[prev_offset : prev_offset + 65536]` bytes; if current file size `< prev_offset`, read from `0` up to 64 KiB; additionally keep the `<3s` consecutive fast-503 heuristic as an independent fallback when `colab.log` is unavailable.
- **[Risk] User has browser tab open while GPU.Boats runs `llama-server` on the adopted VM** → Mitigation: Browser notebook opens a lightweight idle Python kernel (~0 VRAM); GPU.Boats runs `llama-server` / `ComfyUI` in a detached subprocess group and keeps the runtime alive via 5-minute `/healthz` keepalives. UI explicitly advises: "接管就绪后可直接关闭浏览器标签页，但切勿点击 Colab 菜单中的「断开连接并删除运行时」".
- **[Risk] Detach-only leaves remote Colab VM running and accruing CU outside GPU.Boats** → Mitigation: Default sleep/idle-TTL/budget enforcement ALWAYS performs full `colab stop`; `detach_only=true` is only reachable via an explicit secondary button with a confirmation warning explaining that Colab will continue billing CU until manually disconnected.
- **[Risk] Tightening `HuntingConfig` validators breaks existing SQLite rows with `[15, 20, 30]`** → Mitigation: Storage deserialization applies safe runtime clamping (`max(60, step)`, `max(10, cooldown)`) before constructing `HuntingConfig`, while API `POST`/`PATCH` strictly validates the new safe floors (`>= 60s`, `>= 10s`).
- **[Risk] Existing unit tests assert old `15s` / `3s` hunting bounds or `local_name=None` hunting abort** → Mitigation: Explicitly update affected hunting unit tests alongside adding comprehensive new regression tests for anti-abuse guards, rate limits, proxy encryption, and session adoption.

## Migration Plan

1. Idempotent SQLite startup migration in `Storage.init()`:
   - `CREATE TABLE IF NOT EXISTS account_assign_events (...)` + index `(account_id, created_at)`.
   - `ALTER TABLE model_endpoints ADD COLUMN adopted_external INTEGER NOT NULL DEFAULT 0` (when absent).
2. Existing endpoints retain all configs; legacy hunting backoff values `< 60s` or inter-tier cooldown `< 10s` are automatically clamped safely on load.
3. No destructive table rebuilds; rollback simply requires reverting code (extra column and unused table are harmlessly ignored by prior schema).

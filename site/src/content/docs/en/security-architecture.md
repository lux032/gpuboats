---
title: "08. Security Architecture"
description: "Deep dive into GPU.Boats' AES-256-GCM tmpfs Vault, fail-closed orphan billing protection, self-hosted ALTCHA PoW, SSRF pinning, and TLS 1.3 PQC."
lang: "en"
slugKey: "security-architecture"
chapter: "08"
updated: "2026-12-16"
---

# 08. Security Architecture & Threat Model

Because GPU.Boats orchestrates multi-cloud GPU credentials, SSH keys, and remote code execution, every layer is designed around **fail-closed defaults** and **defense in depth**.

---

## Security Boundaries at a Glance

| Protected Asset | Primary Control |
| :--- | :--- |
| Cloud API keys, OAuth tokens & SSH PEM keys | Independent **AES-256-GCM** vault (`/data/vault/*.enc`); never stored in SQLite, logs, or API responses |
| Prevention of orphaned cloud billing | Write-ahead runtime registration + `lease_epoch` fencing + verified stop-and-absence check + automatic account freeze |
| Console auth & credential stuffing defense | Argon2id password hashes + self-hosted **ALTCHA SHA-256 PoW** + adaptive rate limiting + HTTPS-only cookie enforcement |
| Internal network & cloud metadata (SSRF) | DNS resolution checks rejecting private/CGNAT/`169.254.169.254` ranges + IP-pinned outbound connections |
| Harvest-now-decrypt-later transport risk | Production Caddy config enforcing **TLS 1.3** with post-quantum **`X25519MLKEM768`** key exchange |

---

## 1. AES-256-GCM Vault & `/dev/shm` Tmpfs Materialization

Provider secrets are encrypted with a dedicated host-resident root key (`/data/master.key`, mode `0600`) using authenticated encryption bound to the account ID and namespace as AAD.

Every provider invocation follows a strict lifecycle:

1. Acquires an in-process per-account asyncio lock and a bounded cross-process `flock` (60s timeout) to eliminate concurrent credential races.
2. Materializes temporary `0600` credential files exclusively inside `/dev/shm/gpu-boats-run` (RAM-backed `0700` tmpfs mounted `noexec,nosuid`, falling back to a `0700` per-user directory on platforms without `/dev/shm`).
3. Spawns provider subprocesses strictly via `asyncio.create_subprocess_exec` argument lists (**never `shell=True`**) with a minimal allowlisted environment. Job `env_vars` secrets are piped over `stdin` JSON or ephemeral `0600` tmpfs wrappers—**never placed in `/proc/<pid>/cmdline`**.
4. Zero-wipes and unlinks ephemeral files on exit; stale directories from crashed processes are swept safely on startup via PID liveness checks.

---

## 2. Fail-Closed Billing & Orphan Recovery

The worst failure mode in GPU orchestration is assuming a machine stopped while the cloud meter keeps running. GPU.Boats enforces four independent safeguards:

- **Write-ahead registration**: Records `state='creating'` and a unique `attempt_token` in SQLite *before* calling `create_runtime`, ensuring a crash or `SIGKILL` still leaves an auditable handle for the reconciler.
- **Lease-epoch CAS fencing**: Job claims, endpoint drains, and the 3-failure worker health circuit breaker execute atomic SQLite CAS updates (`WHERE state = 'warm' AND lease_epoch = ?`) so stale callbacks can never resurrect a draining or sleeping runtime—and health updates never skip wall-clock CU metering.
- **Verified stop-and-absence**: `stop_runtime` returning exit code `0` is not enough; the scheduler re-queries `list_sessions` and only marks `released` once absence is confirmed.
- **Automatic account freeze**: Any unconfirmed release freezes the account immediately, halting new dispatches until the reconciler confirms cleanup or an admin resolves it via an audited `acknowledge-stopped` call.

---

## 3. Self-Hosted ALTCHA PoW & Log Sanitization

![Sign-in screen with local Web Worker ALTCHA PoW](/screenshots/en/01-login-altcha.png)

- **Zero external CAPTCHA dependency**: Sign-in and initial admin setup verify a local Web Worker SHA-256 proof-of-work challenge (baseline `35,000` iterations, dynamically escalating after failed logins). Works cleanly in air-gapped and private VPC networks with zero third-party requests.
- **Atomic replay protection**: Each challenge is HMAC-SHA256 signed with strict expiry and recorded atomically in SQLite upon consumption so replayed solutions are always rejected.
- **Sanitize-before-write logging**: Subprocess stdout/stderr streams pass through a stateful multi-line `LogSanitizer` (redacting Bearer tokens, OAuth refresh tokens, multi-line PEM private keys, and dynamic secret values ≥6 chars) *before* touching `0600` disk logs.

---

## 4. Template & Download Supply-Chain Hardening

- **`trust_remote_code=False` enforced globally**: Template parameter validation and all 15 `templates/*/run.py` scripts explicitly disable Hugging Face remote custom code execution.
- **Strict input path containment**: Multimedia batch templates sanitize JSONL record IDs against a strict character allowlist and assert `.resolve()` stays inside `WORKDIR`, blocking path-traversal writes.
- **No unverified remote `curl | sh`**: Tiered MoE inference (`moe-tiered-inference`) requires pre-installed `strata`/`magnitude` binaries by default and refuses mutable `releases/latest` installer scripts; optional bootstrap is permitted only when an operator pins an immutable HTTPS URL plus exact 64-hex SHA-256 digest.
- **Bounded remote downloads**: Every provider enforces pre-download remote size probes plus post-download `enforce_local_file_max_bytes` verification so oversized remote files cannot exhaust control-plane disk space.

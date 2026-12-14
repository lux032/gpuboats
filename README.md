# GPU.Boats

**Self-hosted AI Native GPU Compute Control Plane** across Google Colab, AutoDL, CompShare (优云智算), RunPod, Kaggle Kernels, Modal, and self-hosted SSH GPU hosts.

> Website: [https://gpu.boats](https://gpu.boats) · Repository: [https://github.com/web-casa/gpuboats](https://github.com/web-casa/gpuboats)

Built for AI Harnesses (**Antigravity**, **Claude Code**, **Codex**, **OpenCode**) and developers who want deterministic execution, single-table async scheduling, VRAM & CU/cost preflight guardrails, Scale-to-Zero on-demand model endpoints (Chat / Embedding / Rerank), Web Auth with Team RBAC & self-hosted ALTCHA PoW, SHA-256 verified artifacts & checkpoints (Local FS or S3 / Cloudflare R2), and a Linear-grade web console — without Kubernetes or Redis.

---

## Key Capabilities

- **Multi-Provider Routing (`ProviderRegistry`)**:
  - **`colab`**: Official `google-colab-cli 0.8.1` isolated in `uv tool` with dual-directory isolation (persistent `$HOME` for `sessions.json` + ephemeral `/dev/shm` tmpfs AES-256-GCM encrypted keyring).
  - **`autodl` / `compshare`**: Domestic China GPU cloud providers (AutoDL & CompShare / 优云智算) with installation-scoped ownership guards (`gb-<installation_id>-*`) and strict SSH execution.
  - **`kaggle` / `modal`**: Serverless GPU execution via Kaggle Kernels (`T4×2` / `P100`) and Modal isolated Sandboxes.
  - **`ssh`**: Self-hosted Linux/macOS GPU & CPU machines over strict OpenSSH/SCP (`BatchMode=yes`, `StrictHostKeyChecking=yes`, `IdentitiesOnly=yes`, tmpfs key unsealing).
  - **`runpod`**: On-demand GPU Pods over allowlisted HTTPS GraphQL (`api.runpod.io`) with automatic SSH public key injection, public port polling, and per-pod TOFU host-key pinning (`StrictHostKeyChecking=accept-new` + `GlobalKnownHostsFile=/dev/null`).
  - **`mock`**: Zero-CU deterministic provider for CI and local verification.
- **Web Auth, Team RBAC & Self-Hosted ALTCHA PoW**:
  - First-boot one-time `gb_setup_*` wizard or env-var headless bootstrap (`GPU_BOATS_ADMIN_USERNAME` / `GPU_BOATS_ADMIN_PASSWORD`), Argon2id hashing, HttpOnly `gpu_boats_session` cookies, CSRF double-submit protection, pure self-hosted SHA-256 ALTCHA Proof-of-Work anti-bot protection, and 3-tier RBAC (`admin` / `operator` / `viewer`).
- **14 Built-in Declarative Compute Templates** (`templates/`) & **Scale-to-Zero Model Endpoints**:
  - Covers `gpu-smoke-test`, `embedding-batch`, `rerank-batch`, `llm-batch-inference`, `moe-tiered-inference`, `translation-batch`, `ocr-pdf-parsing`, `image-design-gen`, `whisper-transcription`, `tts-batch`, `music-gen-batch`, `video-gen-batch`, `embedding-benchmark`, and `llm-eval-arena`, plus OpenAI/Cohere-compatible Scale-to-Zero endpoints (`/api/v1/endpoints/{id}/chat/completions`, `/embeddings`, `/rerank`).
- **Object Storage & Checkpoints**:
  - Pluggable `ArtifactObjectStore` supporting atomic `0600` local storage or S3 / Cloudflare R2 (`verify=True`, HTTPS-only, `s3v4`).
  - Persisted job checkpoints (`POST/GET /api/v1/jobs/{id}/checkpoints`, `GET /api/v1/checkpoints/{id}/download`) with SHA-256 verification.
- **Runtime & Interfaces**:
  - Python `3.15.3` (OpenSSL 3.5 LTS) + FastAPI `0.168` + Granian `2.8` (`--workers 1` + `flock`) + SQLite (`aiosqlite` WAL).
  - Unified REST API (`/api/v1/*` + SSE), `gpu-boats` CLI, stateless **FastMCP 4** forwarding server (`gpu-boats mcp serve`), and **React 19 + Tailwind CSS v4 + A2UI v1.0 Trusted Catalog** Web Console.
  - **TLS 1.3 + PQC**: `deploy/Caddyfile` configures Caddy `2.10+` with TLS 1.3 prioritizing **`X25519MLKEM768`** hybrid post-quantum key exchange.

---

## Quickstart

```bash
cp .env.example .env
# Edit .env and set GPU_BOATS_BOOTSTRAP_API_KEY + GPU_BOATS_DOMAIN
# Optionally configure GPU_BOATS_ARTIFACT_BACKEND=s3 for Cloudflare R2 / S3
docker compose up -d --build
```

### Register Multi-Provider Accounts via CLI

```bash
# Google Colab account
gpu-boats accounts create acc-colab "Google AI Ultra" --provider colab

# Self-hosted SSH GPU server (credentials encrypted into AES-256-GCM Vault)
gpu-boats accounts create acc-ssh "Local RTX 4090" --provider ssh --credentials-file ssh.json

# RunPod on-demand GPU account
gpu-boats accounts create acc-runpod "RunPod Backup" --provider runpod --credentials-file runpod.json
```

### Verify TLS 1.3 PQC Handshake

```bash
openssl s_client -connect gpu.boats:443 -servername gpu.boats \
  -verify_return_error -verify_hostname gpu.boats </dev/null 2>&1 \
  | grep -E "Verify return code|Protocol|Cipher|Negotiated TLS1.3 group"
```

---

## Documentation

- [PROJECT_PLAN.md](PROJECT_PLAN.md)
- [ARCHITECTURE.md](ARCHITECTURE.md)
- [SECURITY.md](SECURITY.md)
- [TEST_PLAN.md](TEST_PLAN.md)
- [AGENTS.md](AGENTS.md)
- [docs/POC_REPORT.md](docs/POC_REPORT.md)

## License

Apache-2.0 — see [LICENSE](LICENSE).

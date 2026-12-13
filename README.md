# Colab.casa

**Self-hosted AI Native GPU Compute Control Plane** for Google Colab, SSH GPU hosts, and RunPod.

Built for AI Harnesses (**Antigravity**, **Claude Code**, **Codex**, **OpenCode**) and developers who want deterministic execution, single-table async scheduling, CU/cost preflight guardrails, declarative model templates, SHA-256 verified artifacts & checkpoints (Local FS or S3 / Cloudflare R2), and an A2UI-powered web console — without Kubernetes or Redis.

---

## Key Capabilities

- **Multi-Provider Routing (`ProviderRegistry`)**:
  - **`colab`**: Official `google-colab-cli 0.8.1` isolated in `uv tool` with dual-directory isolation (persistent `$HOME` for `sessions.json` + ephemeral `/dev/shm` tmpfs AES-256-GCM encrypted keyring).
  - **`ssh`**: Self-hosted Linux/macOS GPU & CPU machines over strict OpenSSH/SCP (`BatchMode=yes`, `StrictHostKeyChecking=yes`, `IdentitiesOnly=yes`, tmpfs key unsealing).
  - **`runpod`**: On-demand GPU Pods over allowlisted HTTPS GraphQL (`api.runpod.io`) with automatic SSH public key injection, public port polling, and per-pod TOFU host-key pinning (`StrictHostKeyChecking=accept-new` + `GlobalKnownHostsFile=/dev/null`).
  - **`mock`**: Zero-CU deterministic provider for CI and local verification.
- **6 Built-in Declarative Compute Templates** (`templates/`):
  - `gpu-smoke-test` — GPU/CUDA verification
  - `embedding-batch` — Batch multilingual embeddings (`trust_remote_code=False`)
  - `rerank-batch` — Cross-encoder reranking (`trust_remote_code=False`)
  - `whisper-transcription` — Audio transcription via pinned `faster-whisper==1.1.1` (JSONL + SRT)
  - `ocr-pdf-parsing` — PDF + OCR via pinned `pymupdf==1.25.5` + `rapidocr-onnxruntime==1.4.4` (JSONL + Markdown)
  - `embedding-benchmark` — Throughput & peak VRAM benchmark
- **Object Storage & Checkpoints**:
  - Pluggable `ArtifactObjectStore` supporting atomic `0600` local storage or S3 / Cloudflare R2 (`verify=True`, HTTPS-only, `s3v4`).
  - Persisted job checkpoints (`POST/GET /api/v1/jobs/{id}/checkpoints`, `GET /api/v1/checkpoints/{id}/download`) with SHA-256 verification.
- **Runtime & Interfaces**:
  - Python `3.15.3` (OpenSSL 3.5 LTS) + FastAPI `0.168` + Granian `2.8` (`--workers 1` + `flock`) + SQLite (`aiosqlite` WAL).
  - Unified REST API (`/api/v1/*` + SSE), `colab-casa` CLI, stateless **FastMCP 4** forwarding server (`colab-casa mcp serve`), and **React 19 + Tailwind CSS v4 + A2UI v1.0 Trusted Catalog** Web Console.
  - **TLS 1.3 + PQC**: `deploy/Caddyfile` configures Caddy `2.10+` with TLS 1.3 prioritizing **`X25519MLKEM768`** hybrid post-quantum key exchange.

---

## Quickstart

```bash
cp .env.example .env
# Edit .env and set COLAB_CASA_BOOTSTRAP_API_KEY + COLAB_CASA_DOMAIN
# Optionally configure COLAB_CASA_ARTIFACT_BACKEND=s3 for Cloudflare R2 / S3
docker compose up -d --build
```

### Register Multi-Provider Accounts via CLI

```bash
# Google Colab account
colab-casa accounts create acc-colab "Google AI Ultra" --provider colab

# Self-hosted SSH GPU server (credentials encrypted into AES-256-GCM Vault)
colab-casa accounts create acc-ssh "Local RTX 4090" --provider ssh --credentials-file ssh.json

# RunPod on-demand GPU account
colab-casa accounts create acc-runpod "RunPod Backup" --provider runpod --credentials-file runpod.json
```

### Verify TLS 1.3 PQC Handshake

```bash
openssl s_client -connect colab.casa:443 -servername colab.casa \
  -verify_return_error -verify_hostname colab.casa </dev/null 2>&1 \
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

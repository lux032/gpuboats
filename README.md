# GPU.Boats

**Self-hosted AI Native GPU Compute Control Plane** across Google Colab, AutoDL, CompShare (优云智算), RunPod, Kaggle Kernels, Modal, and self-hosted SSH GPU hosts.

> Website: [https://gpu.boats](https://gpu.boats) · Repository: [https://github.com/web-casa/gpuboats](https://github.com/web-casa/gpuboats) · 中文手册: [docs/guide/README.md](docs/guide/README.md)

Built for AI Harnesses (**Antigravity**, **Claude Code**, **Codex**, **OpenCode**) and developers who want deterministic execution, single-table async scheduling, VRAM & CU/cost preflight guardrails, Scale-to-Zero on-demand model endpoints (Chat / Embedding / Rerank), Web Auth with 2-tier Team RBAC (`admin` / `member`) & self-hosted ALTCHA PoW, SHA-256 verified artifacts & checkpoints (Local FS or S3 / Cloudflare R2), and a Linear-grade web console — without Kubernetes or Redis.

![GPU.Boats Console — Light Mode](docs/guide/images/00-hero-light.png)

<details>
<summary>Preview Dark Mode Console</summary>

![GPU.Boats Console — Dark Mode](docs/guide/images/00-hero-dark.png)

</details>

---

## Key Capabilities

- **Multi-Provider Routing (`ProviderRegistry`)**:
  - **`colab`**: Official `google-colab-cli 0.8.1` isolated in `uv tool` with dual-directory isolation (persistent `$HOME` for `sessions.json` + ephemeral `/dev/shm` tmpfs AES-256-GCM encrypted keyring).
  - **`autodl` / `compshare`**: Domestic China GPU cloud providers (AutoDL & CompShare / 优云智算) with installation-scoped ownership guards (`gb-<installation_id>-*`) and strict SSH execution.
  - **`kaggle` / `modal`**: Serverless GPU execution via Kaggle Kernels (`CPU` / `T4` / `L4` / `RTXPRO6000` / `TPU_V5E8` / `TPU_V6E8`) and Modal isolated Sandboxes.
  - **`ssh`**: Self-hosted Linux GPU & CPU machines over strict OpenSSH/SCP (`BatchMode=yes`, `StrictHostKeyChecking=yes`, `IdentitiesOnly=yes`, tmpfs key unsealing, and Linux `pidfd` + `/proc` per-PID cleanup).
  - **`runpod`**: On-demand GPU Pods over allowlisted HTTPS GraphQL (`api.runpod.io`) with backend-generated dedicated `ed25519` SSH execution keypairs stored encrypted in Vault, automatic `PUBLIC_KEY` injection, public port polling, and per-pod TOFU host-key pinning (`StrictHostKeyChecking=accept-new` + `GlobalKnownHostsFile=/dev/null`).
  - **`mock`**: Zero-CU deterministic provider for CI and local verification.
- **Web Auth, 2-Tier Team RBAC & Self-Hosted ALTCHA PoW**:
  - First-boot one-time `gb_setup_*` wizard (`0600` `/data/.setup_token`) or env-var headless bootstrap (`GPU_BOATS_ADMIN_USERNAME` / `GPU_BOATS_ADMIN_PASSWORD`), Argon2id hashing, HttpOnly `gpu_boats_session` cookies, CSRF double-submit & Origin protection, pure self-hosted SHA-256 ALTCHA Proof-of-Work anti-bot protection, and 2-tier RBAC (`admin` / `member`) with real-time SSE revocation.
- **66 Open-Source Model Presets, 15 Declarative Templates & Scale-to-Zero Endpoints**:
  - Built-in VRAM & 15-minute CU preflight guardrails (`T4` FP8 hardware block, auto-release back to `0 CU`), 15 batch & evaluation templates (`gpu-smoke-test`, `embedding-batch`, `rerank-batch`, `llm-batch-inference`, `moe-tiered-inference`, `translation-batch`, `ocr-pdf-parsing`, `omni-realtime-eval`, `image-design-gen`, `whisper-transcription`, `tts-batch`, `music-gen-batch`, `video-gen-batch`, `embedding-benchmark`, `llm-eval-arena`), 6 real-time omni-modal models (`JoyAI-VL-Interaction`, `MiniCPM-o 4.5`, `MOSS-VL-Realtime`, `Realtime-Venus`, `Gander`, `Qwen3-Omni-30B-A3B`), plus OpenAI/Cohere-compatible Scale-to-Zero endpoints (`/api/v1/endpoints/{id}/chat/completions`, `/embeddings`, `/rerank`) with daily CU caps, UTC midnight rollover split, and in-flight inference drain.
- **Object Storage & Checkpoints**:
  - Pluggable `ArtifactObjectStore` supporting atomic `0600` local storage or S3 / Cloudflare R2 / MinIO (`s3v4`, HTTPS-only, `AWS_CA_BUNDLE` supported, TLS disable forbidden).
  - Persisted job checkpoints (`POST/GET /api/v1/jobs/{id}/checkpoints`, `GET /api/v1/checkpoints/{id}/download`) with SHA-256 verification.
- **Runtime & Interfaces**:
  - Python `3.15.3` (OpenSSL 3.5 LTS) + FastAPI `0.168` + Granian `2.8` (`--workers 1` + `flock`) + SQLite (`aiosqlite` WAL).
  - Unified REST API (`/api/v1/*` + SSE), `gpu-boats` / `gpuboats` CLI, stateless **FastMCP 4** forwarding server (`gpu-boats mcp serve`), and **React 19 + Tailwind CSS v4 + A2UI v1.0 Trusted Catalog** Web Console.
  - **TLS 1.3 + PQC**: `deploy/Caddyfile` configures Caddy `2.10+` with TLS 1.3 prioritizing **`X25519MLKEM768`** hybrid post-quantum key exchange.

---

## Quickstart

### Option A: Docker Compose + Caddy (Production Recommended)

```bash
cp .env.example .env
# Edit .env: set GPU_BOATS_DOMAIN and GPU_BOATS_ALLOWED_ORIGINS=https://<your-domain>
# Optionally configure GPU_BOATS_ARTIFACT_BACKEND=s3 for Cloudflare R2 / S3 / MinIO
docker compose up -d --build
# Read the one-time setup token (0600) and open https://<your-domain>
docker exec gpu-boats cat /data/.setup_token
```

### Option B: Zero-Docker Local Launch (`uv` + Node.js 26 LTS)

```bash
# 1. Build the Web UI bundle once from a source checkout
(cd web && npm ci --no-audit --no-fund && npm run build)

# 2. Install locked Python 3.15.3 runtime, verify prerequisites, and launch
uv sync --python 3.15.3 --locked --no-dev
uv run --no-dev gpu-boats doctor
uv run --no-dev gpu-boats up --provider-mode mock --host 127.0.0.1 --port 8000 --no-open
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

## User Guide (中文图文用户手册)

| Guide | Topic |
| :---: | :--- |
| **00** | [文档导航与 3 分钟快速了解 GPU.Boats](docs/guide/README.md) |
| **01** | [安装部署与首次安全初始化（Docker / Zero-Docker / ALTCHA）](docs/guide/01-installation.md) |
| **02** | [算力平台接入指南（7 大平台 + 自有 SSH 节点完整步骤）](docs/guide/02-compute-platforms.md) |
| **03** | [快速开始：3 步跑通 66 款开源模型与显存安全体检](docs/guide/03-quick-start.md) |
| **04** | [Scale-to-Zero 按需模型端点与外部 SDK 接入](docs/guide/04-model-endpoints.md) |
| **05** | [接入外部项目、AI 助手（FastMCP 4）、Webhook 与 CLI](docs/guide/05-integrations-mcp.md) |
| **06** | [团队 2 级 RBAC、S3/R2/MinIO 对象存储与离线恢复](docs/guide/06-team-security.md) |

## Engineering & Architecture Docs

- [PROJECT_PLAN.md](PROJECT_PLAN.md)
- [ARCHITECTURE.md](ARCHITECTURE.md)
- [SECURITY.md](SECURITY.md)
- [TEST_PLAN.md](TEST_PLAN.md)
- [AGENTS.md](AGENTS.md)
- [docs/POC_REPORT.md](docs/POC_REPORT.md)

## License

Apache-2.0 — see [LICENSE](LICENSE).

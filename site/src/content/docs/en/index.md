---
title: "GPU.Boats Documentation"
description: "Self-hosted, single-writer GPU compute control plane and Scale-to-Zero on-demand model serving platform for 7 GPU clouds and 60+ open-source models."
lang: "en"
slugKey: ""
chapter: "00"
updated: "2026-12-16"
---

# GPU.Boats Documentation

Welcome to **GPU.Boats** — a self-hosted GPU compute control plane and Scale-to-Zero model serving platform built for solo developers, small teams, and AI coding agents (Antigravity, Claude Code, Codex, OpenCode).

![GPU.Boats Console in Calm Studio Paper Light Mode](/screenshots/en/00-hero-light.png)

<details>
<summary>Preview Calm Midnight Dark Mode console</summary>

![GPU.Boats Console in Calm Midnight Dark Mode](/screenshots/en/00-hero-dark.png)

</details>

---

## GPU.Boats in 3 Minutes

Many developers already pay for Google AI Pro / Ultra (bundled with Colab Compute Units) or juggle AutoDL, CompShare, RunPod, Modal, Kaggle, and self-hosted SSH GPUs. Managing those GPUs by hand breaks down in three predictable ways:

1. **Idle billing and OOM guesswork**: Forgetting to terminate a pod burns quota overnight, while picking the wrong GPU card wastes time on CUDA OOM errors.
2. **Hard to wire into production apps**: Cloud notebooks disallow 24/7 idle runtimes, so websites and RAG pipelines cannot rely on a stable OpenAI or Cohere API endpoint.
3. **Unsafe credential sharing**: Handing raw cloud API keys, OAuth tokens, or SSH private keys to teammates or AI agents creates severe blast-radius risk.

**GPU.Boats solves all three with a lightweight single-writer control plane (no Kubernetes, no Redis, no external database required):**

- **7 compute platforms, 1 encrypted vault**: Unify Google Colab, CompShare, AutoDL, Kaggle Kernels, Modal Sandboxes, RunPod, and self-hosted SSH GPUs. Every secret is sealed with AES-256-GCM at rest and decrypted only inside `/dev/shm` tmpfs during active calls.
- **3-step Quick Start with 66 models**: Includes 66 curated open-source models (covering 8 categories including Realtime Omni) and 15 declarative batch/evaluation templates. Every launch runs a VRAM & 15-minute CU preflight check and releases the remote GPU back to `0 CU` automatically when finished.
- **Scale-to-Zero model endpoints**: Deploy Chat, Embedding, or Rerank models as OpenAI / Cohere compatible APIs. Idle runtimes sleep to `0 CU`, incoming traffic wakes them on demand, and hard daily/monthly CU caps guard your budget.
- **AI-agent native & hardened**: Built-in stateless **FastMCP 4** forwarding server (`gpu-boats mcp serve`), scoped API keys, 2-tier RBAC (`admin` / `member`), self-hosted **ALTCHA PoW**, and **TLS 1.3 + X25519MLKEM768** post-quantum key exchange via Caddy.

---

## Chapter Map

| Chapter | Topic | Best For |
| :---: | :--- | :--- |
| **01** | [Installation & First-Time Setup](/docs/installation/) | Deploying Docker Compose + Caddy PQC, full `.env` reference, Zero-Docker `uv` setup, and upgrades |
| **02** | [Compute Platforms](/docs/compute-platforms/) | Connecting Google Colab, CompShare, AutoDL, Modal, RunPod, Kaggle, and SSH GPU hosts |
| **03** | [Quick Start & 66 Models](/docs/quick-start/) | Filtering the 66-model catalog (8 categories), running VRAM/CU preflight checks, and downloading SHA-256 artifacts |
| **04** | [Scale-to-Zero Model Endpoints](/docs/model-endpoints/) | Serving on-demand Chat, Embedding, and Rerank endpoints with automatic sleep and budget caps |
| **05** | [Integrations, FastMCP 4 & CLI](/docs/integrations-mcp/) | Issuing scoped API keys, connecting AI coding agents via MCP, HMAC webhooks, and CLI reference |
| **06** | [Teams, S3 Storage & Recovery](/docs/team-security/) | Managing 2-tier RBAC members, Cloudflare R2 / S3 storage, `/data` backups, offline recovery, and FAQ |
| **07** | [API & SDK Reference](/docs/api-sdk/) | Drop-in zero-dependency Python & TypeScript clients, REST contracts, and 503 retry semantics |
| **08** | [Security Architecture](/docs/security-architecture/) | AES-256-GCM vault, `/dev/shm` tmpfs isolation, ALTCHA PoW, SSRF pinning, and fail-closed cleanup |

---

## Recommended Starting Paths

- **5-minute local evaluation (zero cost)**: Jump to [01. Installation — Option B: Zero-Docker Local Launch](/docs/installation/#option-b-zero-docker-local-launch) and run with `--provider-mode mock` to explore every workflow without spending GPU quota.
- **Production deployment for apps & teams**: Follow [01. Installation (Docker Compose)](/docs/installation/#option-a-docker-compose--caddy-recommended) → [02. Compute Platforms](/docs/compute-platforms/) → [04. Scale-to-Zero Endpoints](/docs/model-endpoints/) → [05. Integrations & MCP](/docs/integrations-mcp/).

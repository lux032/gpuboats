# Colab.casa

**Self-hosted AI Native GPU Compute Control Plane** for Google Colab (and future GPU providers).

Built for AI Harnesses (**Antigravity**, **Claude Code**, **Codex**, **OpenCode**) and developers who want deterministic execution, single-table async scheduling, CU budget preflight & best-effort guardrails, declarative model templates (`embedding-batch`, `rerank-batch`, `gpu-smoke-test`), SHA-256 verified artifacts, and an A2UI-powered web console — without Kubernetes or Redis.

---

## Architecture Highlights

- **Runtime**: Python 3.15.3 (standard build, OpenSSL 3.5 LTS) + FastAPI `0.168` + Granian `2.8` (`--workers 1` + `flock`) + SQLite (`aiosqlite` WAL).
- **Colab Provider**: Official `google-colab-cli 0.8.1` isolated in `uv tool` with dual-directory credential isolation (persistent per-account `$HOME` for `sessions.json` + ephemeral `/dev/shm` tmpfs AES-256-GCM encrypted `$XDG_DATA_HOME` keyring + streaming `LogSanitizer`).
- **Interfaces**: Unified REST API (`/api/v1/*` + SSE), `colab-casa` CLI, stateless **FastMCP 4** forwarding server (`colab-casa mcp serve`), and **React 19 + Tailwind CSS v4 + A2UI v1.0 Trusted Catalog** Web Console.
- **TLS 1.3 + PQC**: `deploy/Caddyfile` configures Caddy `2.10+` with TLS 1.3 prioritizing **`X25519MLKEM768`** hybrid post-quantum key exchange.

## Quickstart

```bash
cp .env.example .env
# Edit .env and set COLAB_CASA_BOOTSTRAP_API_KEY + COLAB_CASA_DOMAIN
docker compose up -d --build
```

### Verify TLS 1.3 PQC Handshake
```bash
openssl s_client -connect colab.casa:443 -servername colab.casa \
  -verify_return_error -verify_hostname colab.casa </dev/null 2>&1 \
  | grep -E "Verify return code|Protocol|Cipher|Negotiated TLS1.3 group"
```

## Documentation
- [PROJECT_PLAN.md](PROJECT_PLAN.md)
- [ARCHITECTURE.md](ARCHITECTURE.md)
- [SECURITY.md](SECURITY.md)
- [TEST_PLAN.md](TEST_PLAN.md)
- [AGENTS.md](AGENTS.md)
- [docs/POC_REPORT.md](docs/POC_REPORT.md)

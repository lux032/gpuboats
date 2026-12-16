Please securely install, configure, and verify **GPU.Boats** (self-hosted GPU compute control plane & Scale-to-Zero model serving platform) on my Linux VPS (or local machine).

### My Deployment Parameters (ask me briefly for anything left blank)
- **Target Host**: `<SSH target like "ssh root@1.2.3.4" / "ssh my-vps", or "local machine">`
- **Access Mode**: `<domain pointing to this VPS e.g. gpu.example.com, OR "no domain — use safe SSH tunnel">`
- **Initial Provider Mode**: `<default: colab (live GPU clouds); use mock for 0-CU evaluation>`
- **Also configure local AI Harness MCP (`FastMCP 4`)?**: `<optional: yes / later>`

---

### Mandatory Security & Architecture Guardrails
1. **Preserve Single-Writer SQLite WAL**: GPU.Boats runs `Granian --workers 1` + `flock`. Never increase `--workers` or mount `/data` across multiple writers.
2. **Never Expose Plaintext HTTP Auth to the Public Internet**:
   - **Domain mode**: Run the full `compose.yaml` stack with Caddy 2.10+ (automatic HTTPS, TLS 1.3 preferring post-quantum `X25519MLKEM768`). Set `GPU_BOATS_ALLOWED_ORIGINS=https://<domain>`, `GPU_BOATS_COOKIE_SECURE=always`, and `GPU_BOATS_ALLOW_INSECURE_HTTP_AUTH=false`.
   - **No-domain mode**: Bind port `8000` strictly to **`127.0.0.1:8000`** via `compose.override.yaml` and run only the `gpu-boats` service (no Caddy). Access exclusively via local `ssh -N -L 8000:127.0.0.1:8000`—never expose `0.0.0.0:8000` publicly.
3. **Valid Configuration Values**: `GPU_BOATS_COOKIE_SECURE` only accepts `always`, `auto`, or `never` (never `true`/`false`); keep `GPU_BOATS_ALTCHA_ENABLED=true`; set `.env` permissions to `0600`.
4. **Zero Secret Leakage**: Never print `/data/.setup_token`, passwords, API keys, or cloud credentials in chat output or commit them to Git.
5. **Repository Fallback**: Try `https://github.com/web-casa/gpuboats.git` first; if it returns 404, automatically fall back to `https://github.com/web-casa/colabcasa.git`.

---

### Execute in 5 Structured Steps (Confirm Before Write Actions)

1. **Read-Only Preflight**:
   - Clarify any missing deployment parameters above.
   - Check target OS, RAM/swap (warn or offer to add 2 GB swap if RAM < 2 GB to avoid build OOM), free disk space, Docker Engine & Docker Compose v2.
   - In domain mode, verify ports `80`/`443` are free and check whether the domain's DNS A record resolves to this VPS.
2. **Confirm Plan**: Present preflight findings, target directory (default `/opt/gpu-boats`), and access mode, then ask for my confirmation before making changes.
3. **Deploy**:
   - Prefer downloading/inspecting `install.sh` (`https://gpu.boats/install.sh` or repo `install.sh`) and running it non-interactively (re-running on an existing `.env` automatically preserves config and switches to safe `--upgrade` with SQLite backup unless `--overwrite-env` is explicitly passed):
     - Domain mode: `bash install.sh --domain <domain> --mode <colab|mock> --install-docker --yes`
     - Tunnel mode: `bash install.sh --local-tunnel --mode <colab|mock> --install-docker --yes`
   - Or configure `compose.yaml` + `0600` `.env` directly and wait until `gpu-boats` reports `healthy`.
4. **End-to-End Verification**:
   - Confirm `docker compose ps` shows `gpu-boats` as `healthy`.
   - Verify `/healthz` returns HTTP 200 and `/api/v1/auth/status` responds cleanly.
   - In domain mode, verify TLS 1.3 with `openssl s_client` (`Verify return code: 0`).
5. **Safe Handover**:
   - Return the console URL (or copy-ready `ssh -N -L 8000:127.0.0.1:8000 ...` command in tunnel mode).
   - Provide the exact command for me to privately read the one-time setup token: `docker exec gpu-boats cat /data/.setup_token` (do not print the token yourself).
   - Include the Google Colab auth command (`docker exec -it gpu-boats /app/.venv/bin/gpu-boats accounts auth <account_id> --data-dir /data`) and one-command upgrade (`bash /opt/gpu-boats/install.sh --upgrade`).
   - If I opted into MCP setup, wait until I mint a least-privilege Scoped API Key (`endpoints:invoke` + `jobs:read` + `templates:run`) before configuring `gpu-boats mcp serve`.

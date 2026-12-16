请帮我在 Linux VPS（或本机）上安全安装并验证 **GPU.Boats**（自托管 GPU 算力编排与 Scale-to-Zero 按需模型控制平面）。

### 我提供的部署信息（未填项请你先简短向我确认）
- **部署目标**：`<填写 SSH 连接方式，如 ssh root@1.2.3.4 / ssh my-vps，或填 "本机">`
- **访问方式**：`<填写已解析到该 VPS 的域名，如 gpu.example.com；若暂无域名请填 "无域名，用安全 SSH 隧道">`
- **初始运行模式**：`<默认 colab（真实云端算力）；如果只想 0 费用体验填 mock>`
- **是否顺手帮我配置本机 AI 助手 MCP（FastMCP 4）**：`<可选：是 / 暂不需要>`

---

### 必须遵守的安全与架构硬性红线
1. **单写架构不可篡改**：GPU.Boats 采用 SQLite WAL 单写进程（`Granian --workers 1` + `flock`），严禁调大 `--workers` 或多实例共挂同一 `/data` 卷。
2. **绝不向公网裸奔明文 HTTP 登录**：
   - 有域名时：通过 `compose.yaml` 内置 Caddy 2.10+ 自动签发 HTTPS（TLS 1.3 + `X25519MLKEM768`），`.env` 中 `GPU_BOATS_ALLOWED_ORIGINS=https://<域名>`、`GPU_BOATS_COOKIE_SECURE=always`、`GPU_BOATS_ALLOW_INSECURE_HTTP_AUTH=false`。
   - 无域名时：仅允许通过 `compose.override.yaml` 将容器 `8000` 端口绑定到 **`127.0.0.1:8000`**（仅启动 `gpu-boats` 服务，不启动 Caddy），用户从本机通过 `ssh -N -L 8000:127.0.0.1:8000` 访问，绝不监听 `0.0.0.0:8000` 对公网开放。
3. **合法配置枚举防踩坑**：`GPU_BOATS_COOKIE_SECURE` 只允许 `always` / `auto` / `never`（切勿写 `true`/`false`）；保持 `GPU_BOATS_ALTCHA_ENABLED=true`；`.env` 权限必须为 `0600`。
4. **绝不泄露敏感凭据**：严禁在对话日志里回显 `/data/.setup_token` 明文、管理员密码、API Key 或云平台密钥；不要把任何凭据写入 Git。
5. **仓库回退策略**：优先克隆 `https://github.com/web-casa/gpuboats.git`，若返回 404 则自动回退至 `https://github.com/web-casa/colabcasa.git`。

---

### 请按以下 5 步执行（写操作前先报计划让我确认）

1. **只读环境预检**：
   - 若我未填写上方 3 项核心信息，先向我确认。
   - 检查目标主机 OS、内存/Swap（<2 GB 且无 Swap 时提醒或询问添加 2 GB Swap 防构建 OOM）、可用磁盘、Docker Engine 与 Docker Compose v2；
   - 有域名时检查 `80`/`443` 端口是否被 Nginx/Apache 占用，并核对域名 DNS A 记录是否指向该 VPS。
2. **确认部署计划**：向我汇报预检结果、将使用的安装目录（默认 `/opt/gpu-boats`）与访问模式，获得我同意后再动手。
3. **执行部署**：
   - 优先下载并审阅官方脚本 `install.sh`（支持 `https://gpu.boats/install.sh` 或仓库内 `install.sh`），以非交互参数执行（若目标目录已存在 `.env`，默认会保留原配置并自动转入含 SQLite 备份的 `--upgrade` 安全升级，除非显式传入 `--overwrite-env`）：
     - 有域名：`bash install.sh --domain <域名> --mode <colab|mock> --install-docker --yes`
     - 无域名：`bash install.sh --local-tunnel --mode <colab|mock> --install-docker --yes`
   - 若本机无法访问 `install.sh`，则按仓库内 `compose.yaml` + `.env`（`chmod 600`）手工部署并等待 `gpu-boats` 变为 `healthy`。
4. **端到端验收**：
   - 检查 `docker compose ps` 确认 `gpu-boats` 为 `healthy`；
   - 校验 `/healthz` 返回 HTTP 200 与 `/api/v1/auth/status` 正常响应；
   - 有域名时用 `openssl s_client` 验证 TLS 1.3 与证书校验通过（`Verify return code: 0`）。
5. **安全交付清单**：
   - 给出浏览器访问地址（无域名时给出可直接复制的 `ssh -N -L 8000:127.0.0.1:8000 ...` 隧道命令）；
   - 给出让我自己私有读取一次性初始化令牌的命令：`docker exec gpu-boats cat /data/.setup_token`（不要替我打印明文）；
   - 附上后续接入 Google Colab 的授权命令（`docker exec -it gpu-boats /app/.venv/bin/gpu-boats accounts auth <account_id> --data-dir /data`）与日后一键升级命令（`bash /opt/gpu-boats/install.sh --upgrade`）；
   - 若我需要配置本机 MCP，待我在网页端签发最小权限 Scoped API Key（`endpoints:invoke` + `jobs:read` + `templates:run`）后再帮我写入 `mcpServers` 配置。

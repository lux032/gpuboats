---
title: "06. 团队协作、对象存储与运维恢复"
description: "2 级 RBAC 团队成员管理、S3/R2 产物存储、/data 备份红线、离线密码重置与排障 FAQ。"
lang: "zh"
slugKey: "team-security"
chapter: "06"
updated: "2026-12-16"
---

# 06. 团队协作、对象存储与运维恢复

本章涵盖团队多人权限隔离、算力总览与 A2UI 调度、外部 S3 / Cloudflare R2 / MinIO 对象存储配置、生产数据备份红线以及管理员忘记密码时的离线恢复流程。

---

## 一、算力总览与 A2UI 快速调度

左侧 **「算力总览」** 页面汇总了当前工作区的核心资源指标（可用 CU 余额、活跃 GPU 实例数、运行/排队任务数、已接入算力源）、Colab 加速器参考费率表（含 15 分钟估算）以及受信任 **A2UI Trusted Catalog** 快速算力调度面板：

![算力总览与 A2UI 快速算力调度面板](/screenshots/zh/06-overview-runtimes.png)

> **TIP**
> 
> 所有由 A2UI 渲染的消耗算力操作均遵循 **人类二次确认原则**，不会在未经你点击提交的情况下自动开卡扣费。

---

## 二、团队 2 级 RBAC 权限模型与成员隔离

GPU.Boats 采用清晰、无歧义的 **2 级角色权限模型**：`admin`（管理员）与 `member`（普通成员）。

在左侧 **「团队与安全」** 页面，管理员可以查看自身会话作用域、随时修改密码（自动原子轮换会话并吊销其他旧设备）、一键全部设备下线，以及新增、禁用或重置团队成员密码：

![管理员视角：团队与安全管理页](/screenshots/zh/06-team-security.png)

### `admin` 与 `member` 权限矩阵

| 能力范围 | 管理员 (`admin`) | 普通成员 (`member`) |
| :--- | :---: | :---: |
| 浏览快速开始模型库与显存体检 | 允许 | 允许 |
| 按预设模板运行任务 | 允许 | 允许 |
| 调用或手动预热已发布的按需模型端点（`endpoints:invoke`） | 允许 | 允许 |
| 创建、休眠释放或删除按需模型端点（`endpoints:manage`） | 允许 | 禁止 (`403`) |
| 查看/取消/下载任务日志与产物 | 全部工作区任务 | **仅本人创建的任务**（访问他人任务返回 `403`） |
| 相同 `idempotency_key` 幂等命名空间 | 独立隔离 | **按用户独立隔离**（成员之间互不冲突） |
| 停止运行中实例（`/api/v1/runtimes/{id}/stop`） | 任意实例 | 仅本人关联任务所属实例（否则 `403`） |
| 提交原始自定义脚本 / 管理算力平台凭据 | 允许 | 禁止 (`403`) |
| 接入集成（API Key / Webhook）与团队成员管理 | 允许 | **菜单自动隐藏，接口返回 `403`** |

当普通成员（例如 `@lin-dev`）登录控制台时，左侧导航会自动隐藏 **「接入集成」**，**「团队与安全」** 自动切换为个人 **「账户安全」**，且任务列表中只能看到自己提交的任务：

![普通成员（member）视角：菜单自动收敛与跨成员任务严格隔离](/screenshots/zh/06-member-rbac-view.png)

> **IMPORTANT**
> 
> **实时吊销保障**：一旦管理员禁用某位成员或为其重置密码，该成员在所有浏览器上的旧会话会立刻失效返回 `401`，且正在监听的实时 **SSE 日志流也会在每个有界日志块（含终态排空）发送前复核会话并立即触发 `revoked` 事件主动断开**。

---

## 三、外部对象存储（S3 / Cloudflare R2 / MinIO）配置矩阵

默认配置下（`GPU_BOATS_ARTIFACT_BACKEND=local`），任务输入文件、输出产物与 Checkpoint 均以 `0600` 权限保存在 `/data/artifacts`。如果团队需要大容量持久化存储或云端备份，可在 `.env` 中切换为标准 S3v4 兼容后端：

| 存储后端 | `GPU_BOATS_ARTIFACT_BACKEND` | `GPU_BOATS_S3_ENDPOINT_URL` | `GPU_BOATS_S3_REGION` | 额外 TLS 证书 |
| :--- | :--- | :--- | :--- | :--- |
| **本地磁盘（默认）** | `local` | 留空 | 留空 | 不需要 |
| **AWS S3（官方公有云）** | `s3` | **务必留空 `""`**（自动走 AWS 官方区域域名） | 如 `us-east-1` / `ap-northeast-1` | 系统内置根证书 |
| **Cloudflare R2** | `s3` | `https://<account_id>.r2.cloudflarestorage.com` | `auto` | 系统内置根证书 |
| **自建 HTTPS MinIO / Ceph** | `s3` | `https://s3.your-domain.internal:9000` | 如 `us-east-1` | 若为自签 CA，配置 `AWS_CA_BUNDLE` |

示例 `.env` 片段：

```ini
GPU_BOATS_ARTIFACT_BACKEND=s3
GPU_BOATS_S3_ENDPOINT_URL=https://s3.example.com:9000
GPU_BOATS_S3_BUCKET=gpu-boats-artifacts
GPU_BOATS_S3_REGION=us-east-1
GPU_BOATS_S3_PREFIX=gpu-boats/
GPU_BOATS_S3_ACCESS_KEY_ID=你的AccessKey
GPU_BOATS_S3_SECRET_ACCESS_KEY=你的SecretKey
```

> **WARNING**
> 
> **自签 CA 的 S3/MinIO 必须使用合并根证书束**：
> GPU.Boats 强制要求 HTTPS-only 且严禁关闭 TLS 证书校验（将 `AWS_CA_BUNDLE` 设为 `false`/`0`/`no`/`off` 会直接拒绝启动，且默认禁用外部 `AWS_ENDPOINT_URL` 覆盖）。如果使用私有 CA，请把私有根证书追加到系统根证书束，在 `compose.override.yaml` 中将合并证书束挂载到容器（例如 `/etc/ssl/certs/custom-ca-bundle.crt:ro`），并同时在 `environment` 中设置 `AWS_CA_BUNDLE` 与 `SSL_CERT_FILE` 指向该路径，避免影响公网 Hugging Face / 云厂商 API 的 HTTPS 访问。

---

## 四、生产备份红线：保护 `/data` 与 `master.key`

GPU.Boats 的全部持久化状态均位于数据目录 `/data`（Docker 命名卷 `gpu_boats_data`）：

- `/data/gpu_boats.db`（及 `-wal`/`-shm`）：SQLite 控制平面状态库（用户、任务、端点、CU 账本与审计记录）。
- `/data/vault/`：所有算力平台与 SSH 私钥的 AES-256-GCM 密文文件。
- `/data/master.key`：解密 Vault 的根主密钥（权限 `0600`）。

> **CAUTION**
> 
> **切勿丢失 `/data/master.key`！**
> 如果仅备份了 `/data/vault/` 而丢失 `/data/master.key`，所有已加密的算力平台凭据都将永久无法解密，只能重新授权/导入。建议定期在停机或通过 SQLite 在线备份命令将整个 `/data` 目录加密异地备份。

---

## 五、管理员忘记密码：离线安全恢复流程

由于 SQLite 控制平面采用单实例文件锁（`flock`），离线密码重置必须在**停止控制平面进程后**执行：

### Docker Compose 环境

```bash
# 1. 停止控制平面释放单实例文件锁
docker compose stop gpu-boats

# 2. 离线重置指定管理员密码（系统会提示交互输入新密码，并自动吊销其所有旧会话）
docker compose run --rm -it gpu-boats \
  /app/.venv/bin/gpu-boats auth reset-password --offline --username admin --data-dir /data

# 3. 重新启动控制平面
docker compose up -d gpu-boats
```

### Zero-Docker 本机环境

```bash
# 先停止正在运行的 gpu-boats up 进程，然后执行：
uv run --no-dev gpu-boats auth reset-password \
  --offline --username admin --data-dir ~/.local/share/gpu-boats
```

---

## 六、常见故障排查 FAQ

| 现象 | 常见原因 | 排查与解决方式 |
| :--- | :--- | :--- |
| 登录或提交表单报错 `403 CSRF_FAILED`（Origin 不匹配） | `.env` 中 `GPU_BOATS_ALLOWED_ORIGINS` 与浏览器访问地址不一致 | 将 `GPU_BOATS_ALLOWED_ORIGINS` 更新为精确的 `https://<你的域名>` 后重启容器 |
| 直接请求容器 `8000` 端口认证接口报 `400 HTTPS_REQUIRED` | 绕过了 Caddy 反向代理直接走明文 HTTP | 生产环境请始终通过 Caddy 的 `https://` 入口访问；本地调试可经 `ssh -L` 访问 `127.0.0.1` |
| 容器启动报 `ValidationError: cookie_secure` | `.env` 中误将 `GPU_BOATS_COOKIE_SECURE` 写成了 `true` | 改为合法枚举值 `always`、`auto` 或 `never` |
| 唤醒第二个端点报 `503 ENDPOINT_CAPACITY_EXCEEDED` 或 `GLOBAL_ENDPOINT_CAPACITY_EXCEEDED` | 达到单账号（默认 `1`）或全局（默认 `2`）热态上限 | 先休眠其他热态端点，或按配额调大 `GPU_BOATS_MAX_WARM_ENDPOINTS_PER_ACCOUNT` / `GPU_BOATS_MAX_TOTAL_WARM_ENDPOINTS` |
| 算力平台账号变成 `frozen` 无法派发新任务 | 上一次远端实例释放未获明确确认，触发防漏扣费保护 | 登录云厂商控制台确认无残留实例；若存在 `unknown` 运行时先由管理员经 `POST /api/v1/runtimes/<id>/acknowledge-stopped` 留痕核销，若存在 `error`/`stopping` 端点经 `POST /api/v1/endpoints/<id>/acknowledge-stopped` 留痕核销，再执行 `gpu-boats accounts unfreeze <id>` |
| 升级后旧排队任务长期停在 `queued` 且不派发 | 旧版数据库历史任务被自动隔离为 `legacy_unknown` 防误派发付费 GPU | 管理员核实任务归属后调用 `POST /api/v1/jobs/<id>/confirm-mode?target_mode=live` 放行，或直接取消 |
| Webhook 推送失败显示 `redirect_blocked` 或 `400` | 目标返回了 301/302 重定向，或命中了默认私网/云元数据 SSRF 拦截 | 配置直达的最终 HTTPS URL（不跳转）；内网回调需设 `GPU_BOATS_ALLOW_PRIVATE_WEBHOOKS=true` |

# Colab.casa 安全架构与合规规范（SECURITY.md）

**文档版本：** v1.0（含 TLS 1.3 PQC 与 Phase 0 安全实测规范）  
**制定日期：** 2026-12-13

---

## 1. 威胁模型与信任边界

### 1.1 目标用户与信任假设
- 首期面向**受信任的个人开发者与小型内部团队**自托管部署，不承诺面向不可信公网多租户的代码沙箱隔离。
- **本地主密钥威胁模型（明确边界）**：单机 `0600` 主密钥 + `AES-256-GCM` 加密库旨在防范 **Git 误提交、数据目录/备份外泄、非授权本地用户读取、日志旁路泄露与临时文件残留**；无法防范同宿主机 root 权限接管（如需抵御 root 接管，生产环境应将主密钥托管移至 `systemd-creds` / TPM2 / 外部 KMS）。

### 1.2 核心资产清单
1. Google OAuth2 Refresh Token 与 Access Token（高危：泄露可盗刷 CU 与滥用账号）。
2. Colab.casa 管理员密码与 API Key（高危：可提交远端计算任务并消耗预算）。
3. 用户输入数据与模型计算产物（中危：可能含业务私有文本/文档）。
4. 宿主机与控制平面运行环境（高危：严禁任意用户脚本在控制平面宿主机执行）。

---

## 2. Google 凭证安全托管规范（Fail-Closed）

基于 Phase 0 对 `google-colab-cli 0.8.1` 的源码与实测结果，强制执行以下 6 条红线：

1. **禁止收集密码与浏览器 Cookie**：仅允许官方 `colab --auth oauth2`（及后续可选 `adc`）授权流。
2. **双目录强隔离**：
   - `$HOME` 指向按账号持久化的 `0700` 目录（仅存 `sessions.json` 与非敏感设置），每次调用前强制删除可能存在的 legacy `~/.config/colab-cli/token.json`。
   - `$XDG_DATA_HOME` 指向 `/dev/shm/colab-casa-run/<account_id>-<pid>-<rand>/data`（`0700` tmpfs），仅在单次子进程调用期间解密写入 `python_keyring/keyring_pass.cfg`。
3. **强制锁定 Keyring 后端与 Fail-Closed 探针**：
   - 代码内写死 `PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring`（不接受外部环境变量覆盖）。
   - 首次执行前验证隔离 keyring 读写探针；若探针失败直接报错中止，**绝不静默回退到宿主机真实用户 HOME**。
4. **AES-256-GCM 静态加密、按账号互斥与原子回写**：
   - 主密钥 256-bit 随机生成，`0600` 权限独立存放，不与数据库同文件打包备份。
   - **按账号互斥锁**：同一 `account_id` 的凭证解密、CLI 调用与 token 刷新回写必须通过账号级互斥锁（进程内 `asyncio.Lock` + 跨进程 `flock`）串行化，防止并发调用互相覆盖已刷新的 OAuth token。
   - 每次子进程退出后若 token 发生刷新，重新使用随机 96-bit Nonce 进行 AES-256-GCM 加密，通过 `tmp + fsync + os.replace` 原子覆盖密文，随后覆写清零并删除 tmpfs 目录。
5. **`SIGKILL` 残留启动清扫与 tmpfs 边界**：
   - 启动时校验 `/dev/shm` 为 `tmpfs` 且目录权限 `0700`，检查系统 swap 策略（如 `VM 290` 实测 `Swap: 0B`；若宿主机开启 swap，文档需提示 tmpfs 存在换出风险且覆写删除不构成硬件级安全擦除）。
   - 主进程启动清扫 `/dev/shm/colab-casa-run/` 时，**必须先解析目录名中的 `<pid>` 并确认进程已不存在**，避免误删仍在运行的子进程目录；同时明确承认 `SIGKILL` 到进程重启之间存在有限的明文残留风险窗口。
6. **禁止跨边界暴露**：OAuth Token 严禁进入数据库 `jobs.payload_json`、`job_events`、REST 响应、前端状态、MCP 返回值或远端用户脚本环境变量。

---

## 3. 日志脱敏与文件系统安全

- **管道层流式脱敏（先过滤再落盘）**：所有子进程 `stdout`/`stderr` 在内存中逐行通过 `LogSanitizer`（屏蔽 `Bearer ...`、`ya29.*`、`1//*`、`refresh_token`/`access_token`/`client_secret`/`cookie` 及已知动态密钥指纹）后，才写入 `0700` 目录下的 `0600` 日志文件（`data/logs/{job_id}.log`），绝不允许先落明文再事后清洗。
- **子进程调用安全**：全部外部命令使用 `asyncio.create_subprocess_exec` 参数列表，**严禁 `shell=True`**，严禁拼接用户输入构成命令字符串；强制 `start_new_session=True` 以支持 `os.killpg` 彻底回收进程树。
- **路径遍历与解压防护**：Artifact 上传/下载严格校验规范化路径位于 `data/artifacts/<job_id>/` 内，拒绝 `..`、符号链接逃逸与超限文件/压缩炸弹。
- **最小权限运行**：服务进程以非 root 用户运行；**禁止将运行用户加入 `docker` 组**，禁止挂载 `/var/run/docker.sock` 或赋予容器特权模式。

---

## 4. TLS 1.3 与抗量子密码（PQC）安全规范

为抵御“先窃取、后解密（Harvest Now, Decrypt Later, HNDL）”风险，Colab.casa 在入站与出站传输层全面对齐 2026 年主流 PQC 标准（NIST FIPS 203 ML-KEM）：

### 4.1 入站 HTTPS（Control Plane 对外暴露）
- **模式区分**：默认采用 **TLS 1.3 + PQC 优先兼容模式**（优先 `X25519MLKEM768`，对方不支持时允许回退 `X25519` / `secp256r1`）；可选**严格模式**（仅保留 `x25519mlkem768`，不支持即拒绝握手）。
- **标准 Caddyfile 模板（兼容模式）**：
  ```caddyfile
  colab.casa {
      tls {
          protocols tls1.3
          curves x25519mlkem768 x25519 secp256r1
      }
      header {
          Strict-Transport-Security "max-age=31536000; includeSubDomains"
          X-Content-Type-Options "nosniff"
          X-Frame-Options "DENY"
      }
      reverse_proxy 127.0.0.1:8000
  }
  ```
- **CDN / 边缘协同**：若前面挂 Cloudflare，客户端↔边缘与边缘↔源站是两段独立连接；**边缘回源段是否实际协商 PQC 标为待实测项**，需通过 Cloudflare 观测手段单独验证，不得因源站支持即假定全链路 PQC。
- **证书说明**：当前 Web PKI 仍使用标准 ECDSA P-256 / RSA 证书，`X25519MLKEM768` 保护的是会话前向保密密钥交换，无需更换公网 CA 证书。

### 4.2 出站 HTTPS（Control Plane → Google / HuggingFace / S3）
- 运行底座锁定 **Debian 13 + Python 3.15.3 + OpenSSL 3.5 LTS（`3.5.10`）**，默认优先协商 TLS 1.3 `X25519MLKEM768`（远端不支持时由 OpenSSL 自动回退经典曲线）。
- **禁止行为**：严禁在 `httpx` / `ssl.SSLContext` 中设置 `verify=False`、严禁将最低版本放宽到 TLS 1.2 以下（目标支持 TLS 1.3 时强制 TLS 1.3 优先）、严禁硬编码不含 `X25519MLKEM768` 的旧式曲线列表。

### 4.3 PQC 握手分段验收命令（纳入发布检查）
```bash
# 1) 直连源站：验证证书链 + 主机名 + 默认客户端（不强指 -groups）优先协商 X25519MLKEM768
openssl s_client -connect <origin_ip>:443 -servername colab.casa \
  -verify_return_error -verify_hostname colab.casa </dev/null 2>&1 \
  | grep -E "Verify return code|Protocol|Cipher|Negotiated TLS1.3 group"

# 2) 公网边缘（如 Cloudflare）：分别测试默认协商与显式 -groups X25519MLKEM768
openssl s_client -connect colab.casa:443 -servername colab.casa \
  -verify_return_error -verify_hostname colab.casa </dev/null 2>&1 \
  | grep -E "Verify return code|Protocol|Cipher|Negotiated TLS1.3 group"
```

---

## 5. 算力安全、模板供应链与 A2UI 安全

1. **任意代码执行边界**：用户脚本与模板脚本**只能在远端 Colab Runtime 执行**，严禁在 Control Plane 宿主机直接 `exec` 或 `subprocess` 执行用户提交的 Python 代码。
2. **模板供应链完整锁定**：
   - 内置模板须锁定完整依赖图与包哈希（`uv.lock` / `--require-hashes`），禁止运行时无锁 `pip install`；
   - HuggingFace 等模型权重须固定不可变 `revision`（commit SHA），**默认禁止 `trust_remote_code=True`**（例外须人工审核并显式标注）；
   - 模板入库记录内容 SHA256 摘要与审核版本；限制 `template.yaml` 文件大小（`<= 64 KiB`）、Schema 嵌套深度与产物大小上限，**所有远端下载产物均视为不可信数据**，禁止反序列化 `pickle`/可执行格式。
3. **CU 预算预检与尽力止损（Best-Effort Guardrail）**：
   - **明确边界**：因 Google Colab 费率动态调整、扣费统计延迟、断网或远端停止失败等外部因素，本平台预算控制属于**预检与尽力止损**，不承诺 Provider 服务端硬封顶。
   - 启动前按 `estimated_cu_per_hour × timeout_seconds` 预检，并检查 `usage_snapshots` 新鲜度（余额采样过期超阈值时拒绝自动启动新 GPU）与同账号并发预算预留；
   - 超时双端生效：本地 watchdog 触发有界取消与 `colab stop`；远端脚本内置 `signal.alarm(CASA_TIMEOUT_SECONDS)` 终止计算进程（注意：`signal.alarm` 仅停脚本不销毁 Runtime，Runtime 释放仍由 Control Plane 负责）；
   - 全局配置支持一键成本熔断开关（Kill Switch），立即阻止所有新 GPU 申请。
4. **A2UI 前端与动作安全（Phase 3.5/4）**：
   - 采用版本化消息 Schema、受信任组件与属性白名单（Trusted Catalog）、URL 协议白名单（仅允许 `https:` / 相对路径，禁止 `javascript:`/`data:`）及消息大小/深度上限；
   - **禁止将 Agent 输出文本视为审批结果**：任何触发任务提交、参数修改重试或消耗 CU 的动作，必须经服务端鉴权、参数与预算重校验、防重放令牌，并在前端由人类显式点击确认。

---

## 6. 身份认证、浏览器边界与平台合规红线

- **Web 会话安全**：单管理员密码使用 Argon2id 哈希存储；登录接口实施速率限制（防爆破）；会话 Cookie 强制 `HttpOnly; Secure; SameSite=Lax`，规定明确过期时间与服务端撤销表；所有状态修改请求校验 CSRF Token 与可信 `Origin`/`Host` 头。
- **API Key 与远程 MCP 安全**：API Key 使用高熵随机生成，**仅在创建响应中展示明文一次**，数据库仅存哈希；强制最小权限 `scopes`（如 `jobs:read`、`jobs:write`、`admin`）并记录审计日志；远程 Streamable HTTP MCP 强制 Bearer API Key 鉴权、可信来源校验与请求限流。
- **Google Colab 平台合规红线（严禁触碰）**：
  - 禁止将 Colab 包装为永久在线生产 Web 服务或 API 网关；
  - 禁止通过伪造活跃/保活脚本规避空闲回收；
  - 禁止多账号自动轮换以绕过平台配额或反滥用策略；
  - 尊重 Provider 返回的配额不足、资源不可用与实例回收信号，有限退避而非高频轰炸。

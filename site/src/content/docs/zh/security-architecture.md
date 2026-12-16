---
title: "08. 安全架构与威胁模型"
description: "深入了解 GPU.Boats 的 AES-256-GCM 密库、/dev/shm 内存盘隔离、自托管 ALTCHA PoW、SSRF DNS 钉扎与防孤儿计费设计。"
lang: "zh"
slugKey: "security-architecture"
chapter: "08"
updated: "2026-12-16"
---

# 08. 安全架构与威胁模型

GPU.Boats 直接托管用户的多云 GPU 凭据、SSH 私钥与计算任务脚本，因此在架构设计之初即以 **Fail-Closed（失败即安全收紧）** 与 **纵深防御** 为第一原则。

---

## 核心威胁模型边界

| 保护资产 | 防护机制 |
| :--- | :--- |
| **云平台 OAuth Token / API Key / SSH 私钥** | 独立 AES-256-GCM 密库（`/data/vault/*.enc`），严禁写入 SQLite、日志或前端响应 |
| **防孤儿实例持续扣费** | Write-Ahead 登记 + `lease_epoch` 围栏 + 单释放所有权 + 无法核实即冻结账号 |
| **控制台账号与抗暴力破解** | Argon2id 密码哈希 + 自托管 ALTCHA SHA-256 PoW + 渐进限速 + 禁用不安全明文 HTTP 登录 |
| **内网与云元数据防探测（SSRF）** | Webhook 与外部元数据拉取强制校验公网 IP、永久封禁 `169.254.169.254` / `100.64.0.0/10` 并将请求钉扎到已校验 IP |
| **传输层抗量子窃听** | Caddy 生产入口强制 TLS 1.3 并优先协商 `X25519MLKEM768` 后量子混合密钥交换 |

---

## 1. AES-256-GCM 凭证密库与 `/dev/shm` 内存盘隔离

所有云平台账号凭据（Google Colab OAuth2 Keyring、RunPod/AutoDL/CompShare/Modal/Kaggle API Key、SSH PEM 私钥、Webhook 签名密钥）均采用独立主密钥加密存储在 `/data/vault/`，并在加密时绑定 AAD（账号 ID 与命名空间）。

调用远端 Provider 时遵循严格生命周期：

1. 获取每账号异步锁与带 60 秒超时的跨进程 `flock` 文件锁，杜绝并发覆盖。
2. 仅在 `/dev/shm/gpu-boats-run/`（权限 `0700`、`noexec,nosuid` 内存盘；无 `/dev/shm` 平台自动回退至受限临时目录）内解密临时凭据文件（权限 `0600`）。
3. 子进程一律使用 `asyncio.create_subprocess_exec` 参数列表（**严禁 `shell=True`**），并通过独立最小化环境变量启动；业务脚本的 `env_vars` 全部经 `stdin` JSON 或 `0600` 临时包装脚本传入，**绝不出现在 `/proc/<pid>/cmdline` 中**。
4. 调用退出后立即用零字节覆写并删除内存盘中的临时文件；若发生异常，启动期 `cleanup_stale_run_dirs()` 会按 PID 存活校验清理历史残留目录。

---

## 2. 防孤儿计费与 Fail-Closed 回收机制

GPU 编排最危险的故障不是报错，而是「控制平面以为关机了，云厂商却仍在按小时扣费」。GPU.Boats 通过四层护栏防止失控计费：

- **Write-Ahead 登记**：在发起 `create_runtime` 之前先向 SQLite 写入 `creating` 状态与唯一 `attempt_token`，即便进程被 `SIGKILL`，重启后的 Reconciler 也能定位未决实例。
- **Lease Epoch 围栏 + 原子 CAS**：作业领取与按需端点状态流转均带单调递增的 `lease_epoch` 校验；健康熔断计数器使用单事务原子 `WHERE state = 'warm' AND lease_epoch = ?` 更新，杜绝并发状态回退。
- **释放后强制二次核验**：调用 `stop_runtime` 返回成功并不直接视为释放，调度器会再次调用 `list_sessions` 确认目标实例彻底消失后，才原子标记 `released`。
- **无法确认即冻结账号**：一旦遇到网络中断、未知创建结果或停机核验失败，系统立刻将对应账号置为 `frozen`，停止一切新任务派发，直到 Reconciler 回收成功或管理员通过 `acknowledge-stopped` 审计接口确认。

---

## 3. 自托管 ALTCHA PoW 与 2 级 RBAC

![登录页与自托管 ALTCHA PoW 安全验证](/screenshots/zh/01-login-altcha.png)

- **零外部第三方依赖**：登录与初始化采用纯本地 Web Worker 求解的 ALTCHA SHA-256 工作量证明（默认难度 `35,000` 次，失败后自适应抬升），无需连接 Cloudflare Turnstile 或 Google reCAPTCHA，纯内网环境同样开箱即用。
- **重放与篡改防护**：挑战参数经 HMAC-SHA256 签名并绑定严格过期时间，服务端在 SQLite 事务内原子登记已消费 Challenge，任何重放请求一律拒绝。
- **Cookie 与 CSRF 防线**：会话令牌存为 `HttpOnly; SameSite=Strict; Secure` Cookie，全部写操作校验 `X-CSRF-Token` 与 `Origin` / `Sec-Fetch-Site` 请求头。
- **日志先脱敏再落盘**：所有子进程输出经有状态多行 `LogSanitizer`（覆盖 Bearer Token、OAuth Refresh Token、PEM 私钥块及长度 ≥6 字符的动态密钥值）实时过滤后再写入 `0600` 日志文件。

---

## 4. 模板与远端执行供应链防线

- **强制 `trust_remote_code=False`**：模板参数校验层与 15 套 `run.py` 执行脚本统一默认禁用 Hugging Face 远程自定义代码执行。
- **锁定依赖与输入边界**：模板批处理脚本固定核心推理库版本，输入 JSONL 中的 `id` 均经严格白名单与工作目录越界校验，彻底阻断路径穿越写入。
- **禁止未校验远端安装脚本**：`moe-tiered-inference` 模板默认要求远端环境预装 `strata`/`magnitude` 二进制，禁止无校验拉取 `releases/latest/download/install.sh`；仅当运维显式提供不可变 HTTPS URL 与 64 位 SHA-256 校验和时方允许引导安装。
- **产物与下载体积硬上限**：所有 Provider（Colab / SSH / RunPod / AutoDL / CompShare / Modal / Kaggle）均强制执行下载前远端体积探测与落盘后复核，单文件超过上限立即拒绝并清理，保护控制平面磁盘安全。

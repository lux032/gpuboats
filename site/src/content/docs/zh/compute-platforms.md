---
title: "02. 算力平台接入指南"
description: "统一接入 Google Colab、优云智算、AutoDL、Kaggle、Modal、RunPod 与自有 SSH GPU 主机。"
lang: "zh"
slugKey: "compute-platforms"
chapter: "02"
updated: "2026-12-16"
---

# 02. 算力平台接入指南

GPU.Boats 支持将国内外云端 GPU 订阅、按量弹性算力与自有 Linux GPU/CPU 节点统一接入同一工作台。所有平台密钥、OAuth Token 与 SSH 私钥均经 **AES-256-GCM** 加密存入本机 Vault，执行时仅在 `/dev/shm` 内存盘临时解封并在调用结束瞬间覆写擦除。

![已接入算力平台总览](/screenshots/zh/02-platforms-overview.png)

---

## 支持的 7 大算力平台 + Mock 模式对比

在左侧菜单进入 **「算力平台 → + 接入新平台」**，可根据地域、计费方式与用途按三步向导选择接入：

![接入新算力平台引导页](/screenshots/zh/02-add-platform-wizard.png)

| 平台标识 (`provider`) | 计费与额度 | 支持卡型 | 按需模型端点 | 凭据与安全特性 |
| :--- | :--- | :--- | :---: | :--- |
| **`colab`**（Google Colab） | Google AI Pro/Ultra 订阅 CU | T4 / L4 / G4 / A100 | 支持 | 官方 OAuth2 终端授权，`$HOME` 与 `/dev/shm` 双目录隔离，绝不触碰 Google 密码 |
| **`compshare`**（优云智算） | 人民币按量（CNY） | RTX4090 / RTX3090 / L40S / A100 / H100 / H200 等 | 支持 | 强制 `--no-us3 --no-cfs` 防误开月付盘，支持最高单价限价与独立 tmpfs HOME |
| **`autodl`**（AutoDL 弹性算力） | 人民币按量（现金 + 代金券分离核算） | RTX4090 / RTX3090 / L40S / A40 / A100 / H100 等 | 支持 | 仅放行 `*.autodl.com`，两段式停机确认防漏扣费，禁用密码登录仅支持 OpenSSH 私钥 |
| **`kaggle`**（Kaggle Kernels） | 每周免费 GPU/TPU 配额 | CPU / T4 / L4 / TPU_V5E8 等 | **仅批处理** | 强制私有脚本 `is_private=true`，`kaggle.json` 于 tmpfs `0600` 解封，输入限 8 MB |
| **`modal`**（Modal Serverless） | 美元按秒计费（USD） | T4 / L4 / A10G / A100 / H100 等 | 支持 | 只读 `whoami` 探测 + 动态超时取消 + 独立 Sandbox 隔离 |
| **`runpod`**（RunPod 按量 GPU） | 美元按秒计费（USD） | RTX4090 / L40S / A100 / H100 等 | 支持 | 仅放行 `api.runpod.io` HTTPS GraphQL，后端自动生成独立 `ed25519` SSH 密钥对加密入 Vault、创建 Pod 时注入 `PUBLIC_KEY` 并执行 TOFU 主机指纹锁定 |
| **`ssh`**（自有 Linux GPU/CPU 节点） | 自有算力（零平台抽成） | CPU / GPU（取决于节点硬件） | 支持 | 严格 OpenSSH (`BatchMode=yes`, `StrictHostKeyChecking=yes`, `IdentitiesOnly=yes`)，Linux `/proc` + `pidfd` 逐 PID 精确清理 |
| **`mock`**（本地模拟） | 虚拟 1000 CU（零真实费用） | 全部卡型 | 支持 | 确定性零费用联调与新流程演练 |

---

## 接入方式一：Google Colab 订阅算力

适用于已开通 Google AI Pro / Ultra 的用户，零额外云账单复用订阅附带的 Compute Units。

1. 在控制台点击 **「算力平台 → + 接入新平台 → Google Colab 订阅算力」**，先登记账号 ID（例如 `colab-pro-main`）与显示名称（例如 `Google Colab Pro（主账号）`）。
2. 在部署 GPU.Boats 的服务器上执行官方 OAuth2 终端授权命令（Docker 环境请显式传入 `--data-dir /data` 或依赖容器内 `GPU_BOATS_DATA_DIR=/data`）：
   ```bash
   # Docker 部署
   docker exec -it gpu-boats \
     /app/.venv/bin/gpu-boats accounts auth colab-pro-main --data-dir /data

   # Zero-Docker 本机部署
   uv run --no-dev gpu-boats accounts auth colab-pro-main
   ```
3. 按终端提示打开 Google 官方授权链接，完成确认后将授权码粘贴回终端。GPU.Boats 会自动完成 OAuth2 Token 加密落盘，并立即清空 `/dev/shm` 临时目录。
4. 回到网页点击 **「同步余额」**，即可看到实时 CU 余额并开始调度任务。

> **TIP**
> 
> 强烈建议为每个账号设置 **月度 CU 上限（`max_monthly_cu`，采用滚动 30 天窗口）**，同时覆盖批处理任务（含已启动后取消的实际消耗）与按需模型端点消耗，防止意外刷光订阅额度。

---

## 接入方式二：自有 Linux SSH GPU/CPU 节点（完整实测流程）

如果你在本地机房、内网或云主机有一台配备 NVIDIA GPU（如 RTX 4090 / L4 / A100）或纯 CPU 的 Linux 服务器，可通过严格 OpenSSH 协议零代理接入。

### 第 1 步：准备专用 SSH 密钥对与主机指纹

在目标计算节点上建议创建**独立的非 root 专用计算用户**（不要赋予 `docker` 组或免密 `sudo`），将公钥写入该用户的 `~/.ssh/authorized_keys`。

随后请通过云厂商控制台或独立可信渠道核对目标节点的 `ed25519` 主机指纹（避免盲目信任现场扫描结果），并在受信任网络中采集写入 `known_hosts.txt`：

```bash
ssh-keyscan -H -t ed25519 <你的节点IP或域名> > known_hosts.txt
# 请比对指纹与节点上 `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub` 一致
ssh-keygen -lf known_hosts.txt
```

### 第 2 步：以受限权限（`umask 077`）准备 `ssh.json` 凭据文件

`ssh` 平台的凭据 Schema 严格要求包含以下字段。为避免文件创建瞬间暴露给同机其他用户，请**先设置 `umask 077`** 再生成 `ssh.json`：

```bash
(
  umask 077
  python3 - << 'PY' > ssh.json
import json, pathlib

creds = {
    "host": "10.20.0.93",
    "user": "gpuworker",
    "port": 22,
    "private_key_pem": pathlib.Path("~/.ssh/gpu_node_ed25519").expanduser().read_text(),
    "known_hosts": pathlib.Path("known_hosts.txt").read_text().strip(),
    "remote_root": "/home/gpuworker/.cache/gpu-boats-sessions",
    "python_bin": "python3",
}
print(json.dumps(creds, indent=2))
PY
)
```

### 第 3 步：通过 CLI 安全导入并立即清理明文文件

网页端「接入新平台 → 自有 SSH 节点」向导会引导你生成命令，推荐直接在**宿主机**通过 CLI 经 HTTPS 导入（避免在浏览器粘贴超长私钥，也避免 Docker 容器内 UID `10001` 文件权限不一致）：

```bash
export GPU_BOATS_URL="https://gpu.example.com"
export GPU_BOATS_API_KEY="gb_你的管理员密钥"

gpu-boats accounts create ssh-rtx4090-node "自建 RTX 4090 计算节点" \
  --provider ssh \
  --credentials-file ssh.json

# 导入完成后立即删除本地明文凭据文件
rm -f ssh.json
```

> **NOTE**
> 
> **关于裸 SSH 节点的进程清理与 OS 隔离边界说明**：
> - GPU.Boats 在每次调用 SSH 节点时都会在独立 `.gb_exec/` 目录生成随机 `run-<12位十六进制>.py` 脚本并开启 `PYTHONSAFEPATH=1`（与输入数据目录彻底物理分离），注入 `GPUBOATS_WORKDIR` 环境变量；停止运行时依赖 Linux `pidfd_open + pidfd_send_signal` 与 `/proc` 逐 PID 精确校验（因此裸 SSH 节点目前仅支持 Linux 计算主机）。
> - 但受限于无特权裸 SSH 主机缺乏内核级 cgroups 强隔离的操作系统边界，如果运行**不受信任的第三方脚本**（可能主动 `env={}` + `chdir("/tmp")` + `setsid()`），仍强烈建议在目标节点上通过独立受限 Linux 用户、systemd user scope 或容器环境做二次隔离。

---

## 接入方式三：优云智算 / AutoDL / Kaggle / Modal / RunPod

其余 5 大云平台均已内建全中文引导表单与凭据获取提示：

1. 在 **「算力平台 → + 接入新平台」** 中按标签筛选（`国内平台` / `海外平台` / `自有与模拟`）。
2. 点击目标平台卡片进入 **第 2 步「加密登记凭据」**，按卡片上的说明填入对应 API Key / 公私钥 / Token（RunPod 仅填写 API Key 即可，后端会自动生成一对独立 `ed25519` SSH 执行密钥一并加密存入 Vault 并在创建 Pod 时注入）。
3. 点击提交后进入 **第 3 步「验证并开跑」**，点击 **「立即同步验证」** 确认余额或账号连通性正常即可使用。

---

## 账号异常自动冻结与解冻机制

GPU.Boats 贯彻 **Fail-Closed（宁可保守冻结，绝不悄悄漏扣费）** 原则：

- 当远端运行时停止指令失败或无法确认远端实例已彻底释放时，调度器会自动将该算力账号状态切换为 **`frozen`（已冻结）**，暂停该账号下所有新任务与端点唤醒，避免发生“幽灵 GPU”持续扣费。
- 请先登录对应云平台控制台人工确认实例已关机/释放；若账号下仍有处于 `unknown` / `stopping` 的未决运行时记录，管理员需先等待自动巡检确认释放，或在云控制台核实无残留后调用 `POST /api/v1/runtimes/<runtime_id>/acknowledge-stopped` 留痕核销，随后再在控制台或通过 CLI 执行解冻（解冻提交会原子校验冻结代次，避免覆盖并发新冻结）：
  ```bash
  gpu-boats accounts unfreeze <account_id>
  ```
- **跨版本升级隔离提示**：从旧版本数据库升级后，无法确认历史来源的待执行任务或冻结记录会被自动隔离为 `legacy_unknown` 模式，不会自动派发到付费 Live GPU。管理员核实后可通过 `POST /api/v1/jobs/<job_id>/confirm-mode?target_mode=live` 显式放行，或直接取消这些历史排队任务。

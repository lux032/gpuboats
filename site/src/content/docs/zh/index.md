---
title: "GPU.Boats 中文用户手册"
description: "3 分钟了解 GPU.Boats 自托管 GPU 算力编排与 Scale-to-Zero 按需模型控制平面。"
lang: "zh"
slugKey: ""
chapter: "00"
updated: "2026-12-16"
---

# GPU.Boats 中文用户手册

欢迎使用 **GPU.Boats** —— 面向个人开发者、中小型团队与 AI 编程助手（Antigravity / Claude Code / Codex / OpenCode）的自托管 GPU 算力编排与按需模型服务平台。

![GPU.Boats 主控制台（浅色模式）](/screenshots/zh/00-hero-light.png)

<details>
<summary>点击预览深色模式（Dark Mode）控制台</summary>

![GPU.Boats 主控制台（深色模式）](/screenshots/zh/00-hero-dark.png)

</details>

---

## 3 分钟了解 GPU.Boats

很多开发者都订阅了 Google AI Pro / Ultra（自带 Google Colab Compute Units），或同时拥有 AutoDL、优云智算（CompShare）、RunPod、Kaggle、Modal 以及自有 Linux GPU 主机。但直接手工操作这些平台往往存在三大痛点：

1. **额度容易白白浪费**：忘了关机导致整夜计费，或显存预估不准开错卡型导致 OOM 报错。
2. **难以接入自己的项目**：Colab 等平台不允许 24 小时常驻运行，外部网站或 RAG 服务无法直接调用标准 OpenAI / Cohere API。
3. **团队共享与凭证安全难兼顾**：把账号密码或 SSH 私钥散落给成员或 AI Agent 风险极高。

**GPU.Boats 通过一套轻量级自托管控制平面（无需 Kubernetes 或 Redis）一次性解决以上问题**：

- **统一纳管 7 大算力平台**：支持 Google Colab、优云智算、AutoDL、Kaggle Kernels、Modal、RunPod 与自有 SSH 节点，全部凭据以 AES-256-GCM 加密保存在本机 Vault。
- **小白 3 步快速开始**：内置 **66 款热门开源模型**（覆盖 8 大场景，含实时多模态交互）与 **15 套声明式批处理/评测模板**，开跑前自动做显存安全体检与 **15 分钟 CU 预估**，任务跑完自动释放显卡回 `0 CU`。
- **Scale-to-Zero 按需模型端点**：一句话将开源模型部署为标准 OpenAI / Cohere 兼容 API（Chat / Embedding / Rerank）；闲置自动休眠归零，外部请求到达自动唤醒，受每日 CU 硬上限与预算熔断保护。
- **原生 AI 助手与企业级安全**：内置无状态 **FastMCP 4** 工具服务（`gpu-boats mcp serve`）、Scoped API Key 最小权限体系、2 级团队 RBAC（`admin` / `member`）、自托管 **ALTCHA PoW** 人机防护以及 **TLS 1.3 + X25519MLKEM768** 抗量子混合加密。

---

## 文档目录

| 章节 | 主题 | 适合人群 |
| :---: | :--- | :--- |
| **01** | [安装部署与首次安全初始化](/zh/docs/installation/) | 首次搭建 Docker Compose 生产环境，或通过 Zero-Docker `uv` 在本机体验 |
| **02** | [算力平台接入指南](/zh/docs/compute-platforms/) | 接入 Google Colab、国内云 GPU（优云智算/AutoDL）、海外云或自有 SSH 节点 |
| **03** | [快速开始：3 步跑通 66 款开源模型](/zh/docs/quick-start/) | 浏览 66 款模型库（8 大场景）、使用显存安全体检与 15 分钟 CU 预估、查看脱敏日志与 SHA-256 产物 |
| **04** | [Scale-to-Zero 按需模型端点](/zh/docs/model-endpoints/) | 一句话发布 Chat / Embedding / Rerank 兼容接口、外部 SDK 接入与每日预算保护 |
| **05** | [接入外部项目、AI 助手（MCP）与 CLI](/zh/docs/integrations-mcp/) | 签发 Scoped API Key、配置 Antigravity/Claude Code/Codex MCP、Webhook HMAC 验签与 CLI 速查 |
| **06** | [团队协作、对象存储与运维恢复](/zh/docs/team-security/) | 团队 2 级 RBAC 权限管理、S3/R2/MinIO 产物存储、`/data` 备份红线、离线密码重置与排障 FAQ |
| **07** | [API 与 SDK 速查](/zh/docs/api-sdk/) | 单文件零依赖 Python / TypeScript 客户端契约、核心接口与 503 唤醒重试规范 |
| **08** | [安全架构与威胁模型](/zh/docs/security-architecture/) | AES-256-GCM 密库、自托管 ALTCHA PoW、SSRF 钉扎与防孤儿计费回收机制 |

---

## 推荐上手路径

- **如果你只想花 5 分钟在本地体验全部功能**：直接从 [01 安装部署 — 方式 B：Zero-Docker 本地启动](/zh/docs/installation/#方式-bzero-docker-本机零容器快速体验) 开始，选择 `--provider-mode mock` 零费用体验全流程。
- **如果你想部署到云服务器给团队或线上站点使用**：按顺序阅读 [01 安装部署（Docker Compose）](/zh/docs/installation/#方式-adocker-compose--caddy-生产部署推荐) → [02 算力平台接入](/zh/docs/compute-platforms/) → [04 按需模型端点](/zh/docs/model-endpoints/) → [05 接入外部项目](/zh/docs/integrations-mcp/)。

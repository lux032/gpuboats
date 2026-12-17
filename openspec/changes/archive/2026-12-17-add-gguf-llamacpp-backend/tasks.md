# 实施任务清单（Tasks）

## 1. 领域模型、SQLite v4 迁移与模块边界

- [x] 1.1 扩展 `src/gpu_boats/models.py`：`EndpointEngine` 新增 `llamacpp`，新增经边界校验的 `LlamaCppEngineConfig`（及可扩展 `engine_config`）、`model_file`、`allow_risky_deploy` 及结构化预检响应模型（`VramBreakdown`、`GgufVariantInfo`、`T4RecommendationProfile`、`resolved_engine`、`routing_reason`、`verification_status`、`risks`、`detected_formats`、`auxiliary_files`）；验证方式：运行 `uv run ty check src tests` 及模型边界校验单元测试通过。
- [x] 1.2 在 `src/gpu_boats/storage.py` 实现幂等 SQLite v4 迁移与端点 CRUD 更新：将 `model_endpoints.engine` 约束扩展为包含 `'llamacpp'`，新增可空列 `model_file` 与 `engine_config_json`（严格保持静态参数化 SQL 与 `await cur.close()` 后再 `commit()`）；验证方式：在 `tests/test_endpoints.py` 新增 v3 → v4 升级测试确认既有端点记录零丢失。
- [x] 1.3 在 `tach.toml` 注册新模块 `gpu_boats.gguf_probe` 及无环依赖边；验证方式：运行 `uv run tach check` 零错误通过。

## 2. Hugging Face / GGUF 探测、智能路由与显存预检重构

- [x] 2.1 新建 `src/gpu_boats/gguf_probe.py`：实现 GGUF 文件名量化类型解析（`Q2_K`..`Q8_0`、`IQ*`、`F16`/`BF16`/`MXFP4` 等）、分片 GGUF 聚合与完整性校验（`*-00001-of-0000N.gguf`）、主权重与辅助文件（`mmproj`/`imatrix`/adapter）分离、以及纯 Python 有界 GGUF v2/v3 二进制头解析器（`Range: bytes=0-65535`，仅允许 `https://huggingface.co` 与 `*.hf.co`）；验证方式：编写单元测试覆盖单文件、多分片、缺片拦截、辅助文件分离与二进制头解析并全部通过。
- [x] 2.2 升级 `src/gpu_boats/estimator.py` 中的 `fetch_hf_model_metadata()` 与 `preflight_endpoint_model()`：使用 `/api/models/{id}?blobs=true` 与 `/tree/{rev}?recursive=true` 拉取精确文件大小，合并 GGUF 头元数据与 HF `gguf` 摘要，固定 `detected_revision`，实现可解释 `auto` 路由（GGUF → `llamacpp`、SafeTensors/AWQ/GPTQ → 硬件兼容校验后走 `vllm`、Embed/Rerank → `SentenceTransformers`），重构分后端 `VramBreakdown` 显存估算，区分确定性 `blockers` / 可试部署 `risks` / `verification_status`，生成可执行 OOM 调优建议与动态 T4 四档推荐（`speed`/`balanced`/`quality`/`extreme`）；验证方式：在 `tests/test_colab_always_on_and_preflight.py` 新增模拟 `tencent/Hy-MT3-7B-GGUF`、多格式仓库、T4 FP8/BF16 拒绝与分片 GGUF 测试并全部通过。
- [x] 2.3 将更新后的预检、`model_file`、`engine_config` 与 `allow_risky_deploy` 门禁接入 `src/gpu_boats/services.py`（`create_endpoint`、`update_endpoint`）与 `src/gpu_boats/cli.py`（`endpoints create`/`update`）；验证方式：在 `tests/test_api.py` 验证确定性硬拦截即使带 `allow_risky_deploy=true` 仍返回 422，非确定性风险需显式确认后才允许创建。

## 3. CUDA `llama.cpp` Worker 与 Colab 生命周期复用

- [x] 3.1 在 `src/gpu_boats/endpoints.py` 实现 `llamacpp` 引擎解析与 CUDA `llama-server` 回环 Worker 生成器：自动检测 GPU SM 架构与 CUDA（T4 SM 7.5 及以上显卡），优先下载缓存/固定版本预编译 CUDA 二进制并校验 `--list-devices`（失败自动降级带心跳的 `cmake -DGGML_CUDA=ON` 编译），通过 `huggingface_hub` 下载缓存并校验 GGUF（含分片）魔数/大小/SHA256，完整映射 `-ngl`/`--ctx-size`/`--parallel`/`--batch-size`/`--ubatch-size`/`--cache-type-k/v`/`--flash-attn`/`--jinja`/`--alias` 参数，支持健康检查、OOM/架构/量化错误分类与进程组优雅清理；验证方式：在 `tests/test_endpoints.py` 校验生成的 Worker 脚本语法、启动参数与错误处理逻辑通过。
- [x] 3.2 验证 `llamacpp` 端点完整复用 `EndpointManager` 全部生命周期机制（常驻保活、按需休眠、日/月 CU 预算停止、异常退出熔断与自愈重唤醒、重启 Vault Token 恢复、失败回滚清理，以及包含 `model_file`/`engine_config` 的运行态 PATCH 拦截）；验证方式：在 `tests/test_colab_always_on_and_preflight.py` 新增 MockProvider 生命周期集成测试并全部通过。

## 4. 端到端真流式 SSE、请求取消与并发槽位优化（方案 1A）

- [x] 4.1 在 `src/gpu_boats/security.py` 实现快照隔离并发凭证上下文（`isolated_readonly_env`：毫秒级短锁解密拷贝至独立 tmpfs，退出时按需加锁回写刷新后的 token 并安全擦除），并在 `src/gpu_boats/providers/_exec.py` 实现流式行读取执行器（`stream_sanitized_subprocess`，推理 stdout 强制 `log_to_disk=False` 且支持 `cancel_event` 进程组强杀）；验证方式：编写并发锁隔离、日志脱敏与取消清理单元测试并全部通过。
- [x] 4.2 在 `ComputeProvider`（`base.py`、`colab.py`、`mock.py`）新增 `execute_script_stream(...)`，在远端 Worker（`gpuboats_ep_worker.py`）、`EndpointManager.invoke_chat_stream(...)`（含每端点并发信号量、超时与断连 `cancel_event`）、`ControlPlaneServices.invoke_endpoint_chat_stream(...)` 及 `src/gpu_boats/api.py`（`POST /api/v1/endpoints/{id}/chat/completions`）打通跨 `vllm` 与 `llamacpp` 的真增量 SSE 流式传输；验证方式：在 `tests/test_api.py` 与 `tests/test_endpoints.py` 验证多片增量 SSE、Token Usage 统计、客户端断连取消与并发调用均通过。

## 5. 前端交互改造

- [x] 5.1 更新 `web/src/lib/api.ts` 与 `web/src/lib/i18n.ts`，补全 `llamacpp`、`model_file`、`engine_config`、`allow_risky_deploy`、`gguf_variants`、`vram_breakdown`、`t4_recommendations`、`routing_reason`、`verification_status` 与 `risks` 的类型、请求方法及中英文文案；验证方式：运行前端 TypeScript 类型检查零错误通过。
- [x] 5.2 改造 `web/src/components/EndpointsView.tsx`（及受影响的 `QuickStartView.tsx`），保留现有视觉风格与一句话部署体验：自动识别 GGUF 并推荐 `llamacpp` 与理由，展示可选量化文件列表、实际大小、预计显存与剩余显存、安全上下文、T4 四档策略按钮、「一键应用推荐参数」、区分「已实测 / 理论兼容 / 试部署风险 / 不兼容」状态、提供非确定性风险试部署勾选开关，并按引擎动态展示专属高级参数（不将 vLLM 参数套用到 `llamacpp`）及编辑弹窗支持；验证方式：运行 `npm --prefix web run build` 成功并在 Kettu 浏览器实查界面。

## 6. 本机容器更新、质量门禁与真实 Colab T4 验收测试

- [x] 6.1 运行全量静态检查与自动化测试门禁（`uv run ruff check src tests`、`uv run ty check src tests`、`uv run tach check`、`uv run pytest -v`、`npm --prefix web run build`），修复所有问题至 0 错误。
- [x] 6.2 重建并更新本机已部署的 `gpu-boats` 容器（`docker compose up -d --build gpu-boats`，保留 `gpu_boats_data` 数据卷与已登录算力账号），验证 `/healthz`、SQLite v4 迁移、已有账号完整可用，并在 Kettu 浏览器验证前端真实预检与交互。
- [x] 6.3 在真实 Colab T4 环境对 `tencent/Hy-MT3-7B-GGUF` 执行全套验收测试：覆盖 `Q4_K_M` 与 `Q8_0` 部署、`4096` / `8192` 上下文、中日英互译、流式与非流式 API、常驻与按需休眠、Worker 异常退出自愈、CU 预算耗尽正确停止、显存不足错误处理以及既有 `vLLM` 与 `SentenceTransformers` 回归测试；如实记录下载耗时、冷启动耗时、实际显存占用、TTFT、tokens/s、并发性能、长时间稳定性与实际 CU 消耗，仅将真实通过项登记为 `verified`。
- [x] 6.4 交付中文使用文档、变更说明与真实 T4 验收测试报告（如 `docs/gguf-llamacpp-deployment.md` 及必要更新的 `README.md`/`ARCHITECTURE.md`），明确列出尚未验证项与已知限制；验证方式：文档中所有 API/CLI 示例均与当前部署实测一致。

## Workflow follow-up

- 使用独立第二模型执行只读代码 Review（如 `codex-review`），核实并修复全部 P0/P1 问题后再提交。
- 全部验收完成后执行 OpenSpec 归档（`openspec-archive-change`）。

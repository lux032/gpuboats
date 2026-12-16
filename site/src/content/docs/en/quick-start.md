---
title: "03. Quick Start & 60+ Open-Source Models"
description: "Select from 60 curated open-source models and 14 batch templates, run live VRAM & 15-minute CU preflight checks, and download SHA-256 verified artifacts."
lang: "en"
slugKey: "quick-start"
chapter: "03"
updated: "2026-12-16"
---

# 03. Quick Start: Run 60+ Open-Source Models in 3 Steps

The **Quick Start** workspace lets you pick a model, check exact GPU VRAM and 15-minute CU cost before spending a cent, launch a batch workload without writing Dockerfiles, and automatically release the GPU back to `0 CU` on exit.

---

## Step 1: Pick a Model by Workload or GPU Card

The home console displays all **60 curated open-source models** across 7 categories—or toggle **Recipes (14)** to browse the 14 underlying declarative batch templates.

- **Filter by workload**: `LLM (23)`, `RAG (7)`, `Translate (2)`, `Vision (6)`, `Image (14)`, `Audio (5)`, `Media (3)`.
- **Filter by GPU**: Tap `T4`, `L4`, `G4`, or `A100` to show only models that fit your available hardware.
- **At-a-glance 15-minute CU cost**: Every row shows its recommended accelerator and reference 15-minute CU rate (e.g. `~0.5 CU/15m` on T4, `~1.2 CU/15m` on L4).

![Quick Start 60-Model Directory filtered by L4 GPU](/screenshots/en/03-quickstart-models.png)

> **TIP**
>
> Want to test VRAM and CU fit right now without deploying? Use the interactive [60+ Model Directory & VRAM Preflight Calculator](/models/).

---

## Step 2: Live VRAM & CU Preflight Guard

Advancing to Step 2 calls the backend **VRAM & CU Estimator** (`POST /api/v1/estimator/check`) to calculate model weights, KV cache, and runtime activation overhead before provisioning any GPU:

![Step 2 VRAM & CU Preflight Check with Budget Guardrails](/screenshots/en/03-vram-cu-preflight.png)

### Three Guardrails Enforced Before Launch

1. **Deterministic hardware architecture blocks (UI + backend gate)**: NVIDIA T4 (Turing, SM75) blocks both `FP8` and `BF16`, while A100 (Ampere, SM80) blocks native `FP8`. Invalid combinations are deterministically rejected (`422 UNSUPPORTED_QUANTIZATION`) with recommended alternatives (`L4 / G4 / H100` or `AWQ 4-bit / FP16`).
2. **Live VRAM headroom bar**: Shows `Estimated GB / Card VRAM GB` (e.g. `8.05 GB / NVIDIA T4 16 GB (50%)`, plus exact tiered VRAM+RAM numbers for `Strata` / `Magnitude` MoE models like `Qwen4-35B-A3B`) as you switch between `T4 16GB`, `L4 24GB`, `G4 96GB`, and `A100 40GB`.
3. **Mandatory auto-release to `0 CU` + hard budget cap**: Displays reference 15-minute CU spend, account balance, and your hard `max_cu_budget` ceiling. **Auto-Releases to 0 CU** is always enforced by the control-plane scheduler (the green badge is read-only and cannot be turned off).

### Upload Input Files (When Required)

For batch templates such as `embedding-batch` (`input.jsonl`) or `llm-batch-inference` (`prompts.jsonl`), drag or select your file in the **Upload Input File** panel. Staged uploads are integrity-checked with SHA-256, bounded by `GPU_BOATS_MAX_ARTIFACT_BYTES`, and automatically distributed to the remote runtime directory.

Click **Launch Batch Job** (or click **Deploy Scale-to-Zero Endpoint** to publish a persistent on-demand API—see [Chapter 04](/docs/model-endpoints/)).

---

## Step 3: Monitor Sanitized Logs & Download Artifacts

Open **Jobs** from the left navigation to monitor every workspace job with keyword search (`/` shortcut), status/account/template filters, and pagination:

![Jobs Table with Status Filters and Clean Release Audit](/screenshots/en/03-jobs-table.png)

Each row tracks both execution status (`Queued` / `Running` / `Succeeded` / `Cancelled` / `Failed`) and a dedicated **Cleanup** audit badge:
- **`Released`**: Remote GPU termination was executed and independently verified absent via `list_sessions`.
- **`Cleanup Pending` / `Cleanup Unknown`**: If an upstream outage prevented verification, the reconciler retries automatically and freezes the account to stop orphan billing.

### Job Inspector Drawer: Logs, Artifacts & One-Click Reuse

Click any job row to open the **Job Inspector Drawer**:

![Job Inspector Drawer with Sanitized Logs and SHA-256 Artifacts](/screenshots/en/03-job-inspector-logs.png)

- **Sanitized execution logs**: The console drawer polls incremental log chunks every 2 seconds (`GET /api/v1/jobs/{id}/logs`), and the backend also exposes an SSE stream (`GET /api/v1/jobs/{id}/logs/stream`). Every byte passes through the stateful multi-line `LogSanitizer` in memory *before* hitting disk—masking Bearer tokens, OAuth refresh tokens, PEM private keys, and dynamic `env_vars` values.
- **SHA-256 verified artifacts**: Download output files (`smoke_result.json`, `embeddings.jsonl`, `manifest.json`, generated images, or transcripts) with size and SHA-256 checksum verification.
- **Cancel anytime**: Click **Cancel Job** on queued or running jobs to terminate the remote GPU immediately and release quota back to `0 CU`.

---
title: "03. Quick Start & 60+ Open-Source Models"
description: "Select from 60 curated open-source models and 14 batch templates, run live VRAM & 15-minute CU preflight checks, and download SHA-256 verified artifacts."
lang: "en"
slugKey: "quick-start"
chapter: "03"
updated: "2026-12-15"
---

# 03. Quick Start: Run 60+ Open-Source Models in 3 Steps

The **Quick Start** workspace lets you pick a model, check exact GPU VRAM and CU cost before spending a cent, launch a batch workload without writing Dockerfiles, and automatically release the GPU back to `0 CU` on exit.

---

## Step 1: Pick a Model by Workload or GPU Card

The home console displays all **60 curated open-source models** across 7 categories—or toggle to view the **14 underlying declarative templates**.

- **Filter by workload**: `LLM & Agents (23)`, `Embedding & Rerank (7)`, `Translation (2)`, `OCR & Vision (6)`, `Image & Design (14)`, `Speech & TTS (5)`, `Music & Video (3)`.
- **Filter by GPU**: Tap `T4`, `L4`, `G4`, or `A100` to see only models that fit your available hardware.
- **At-a-glance 15-minute CU cost**: Every row shows its recommended card and reference 15-minute CU rate (e.g. `~0.5 CU/15m` on T4, `~1.2 CU/15m` on L4).

![Quick Start 60-Model Directory filtered by category and GPU](/screenshots/03-quickstart-models.png)

> Want to test VRAM and CU fit right now without deploying? Use the interactive [60+ Model Directory & VRAM Preflight Calculator](/models/).

---

## Step 2: Live VRAM & CU Preflight Guard

Advancing to Step 2 runs the backend **VRAM & CU Estimator** (`POST /api/v1/estimator/fit`) to compute:

- **Model weights** (`FP32` / `FP16` / `BF16` / `FP8` / `AWQ 4-bit` / `Q4`),
- **KV cache** for your selected context length,
- **20% runtime activation & fragmentation buffer** (or exact tiered VRAM+RAM figures for `Strata` / `Magnitude` MoE inference on models like `Qwen4-35B-A3B`),
- **Deterministic architecture checks**: T4 (`SM75`) automatically blocks `FP8` and `BF16` before provisioning; A100 (`SM80`) blocks native `FP8`.

![Step 2 VRAM & CU Preflight Check with Budget Slider](/screenshots/03-vram-cu-preflight.png)

Set your **Hard CU Budget Cap** (`max_cu_budget`) and upload input files (`prompts.jsonl`, `texts.jsonl`, `docs.pdf`, or audio files) directly in the browser. Staged uploads are integrity-checked with SHA-256 and bounded by `GPU_BOATS_MAX_ARTIFACT_BYTES`.

---

## Step 3: Monitor Sanitized Logs & Download Artifacts

Click **Launch Job** to enter the queue. Every job gets an idempotency key so retries never duplicate GPU spend.

![Jobs Table with Status Filters and Live Runtime Tracking](/screenshots/03-jobs-table.png)

Click any job row to open the **Job Inspector Drawer**:

- **Live SSE logs**: Every line passes through the stateful `LogSanitizer` in memory before hitting disk—Bearer tokens, OAuth refresh tokens, PEM keys, and custom `env_vars` values are automatically masked.
- **Verified output artifacts**: Download JSONL embeddings, translations, transcripts, generated images, or manifests with SHA-256 verification.
- **Automatic stop-and-verify**: When the script exits, fails, times out, or is cancelled, GPU.Boats terminates the remote GPU, verifies absence via `list_sessions`, settles actual CU, and returns your quota to `0 CU`.

![Job Inspector Drawer with Sanitized Logs and Artifacts](/screenshots/03-job-inspector-logs.png)

Next: [04. Scale-to-Zero On-Demand Model Endpoints →](/docs/model-endpoints/)

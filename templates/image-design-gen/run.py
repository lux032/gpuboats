"""Remote Colab design image generation runner (Ming-Image-0.2-Design / diffusers)."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def _on_timeout(_signum: int, _frame: object) -> None:
    print("REMOTE_TIMEOUT_EXCEEDED", flush=True)
    sys.exit(124)


timeout_s = int(os.environ.get("CASA_TIMEOUT_SECONDS", "900"))
signal.signal(signal.SIGALRM, _on_timeout)
signal.alarm(timeout_s)

model_name = os.environ.get("CASA_MODEL_NAME", "inclusionAI/Ming-Image-0.2-Design")
model_revision = os.environ.get("CASA_MODEL_REVISION") or None
width = int(os.environ.get("CASA_WIDTH", "1024"))
height = int(os.environ.get("CASA_HEIGHT", "1024"))
steps = int(os.environ.get("CASA_NUM_INFERENCE_STEPS", "24"))

t0 = time.time()
try:
    import diffusers  # noqa: F401
except ImportError:
    print("Installing diffusers + accelerate ...", flush=True)
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "diffusers", "accelerate", "safetensors"]
    )

import torch
from diffusers import DiffusionPipeline

WORKDIR = Path(os.environ.get("CASA_WORKDIR", "/content"))
input_path = WORKDIR / "prompts.jsonl"
records: list[dict[str, object]] = []
for idx, line in enumerate(input_path.read_text(encoding="utf-8").splitlines(), start=1):
    s = line.strip()
    if not s:
        continue
    if s.startswith("{"):
        records.append(json.loads(s))
    else:
        records.append({"id": f"img-{idx}", "prompt": s})

dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
pipe = DiffusionPipeline.from_pretrained(
    model_name,
    revision=model_revision,
    torch_dtype=dtype,
    trust_remote_code=False,
)
pipe.enable_model_cpu_offload()

gallery: list[dict[str, object]] = []
for rec in records:
    img_id = str(rec.get("id", f"img-{len(gallery)+1}"))
    prompt = str(rec.get("prompt", ""))
    out_img = pipe(prompt=prompt, width=width, height=height, num_inference_steps=steps).images[0]
    filename = f"{img_id}.png"
    out_img.save(WORKDIR / filename)
    gallery.append({"id": img_id, "prompt": prompt, "filename": filename})

(WORKDIR / "gallery.json").write_text(
    json.dumps(gallery, indent=2, ensure_ascii=False), encoding="utf-8"
)
manifest = {
    "status": "ok",
    "model_name": model_name,
    "count": len(gallery),
    "width": width,
    "height": height,
    "elapsed_seconds": round(time.time() - t0, 3),
}
(WORKDIR / "manifest.json").write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(json.dumps(manifest, ensure_ascii=False), flush=True)

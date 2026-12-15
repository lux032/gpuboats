"""Remote Colab batch AI video generation runner (Wan2.2-TI2V-5B / diffusers)."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _safe_stem(raw_id: object, fallback: str) -> str:
    candidate = str(raw_id or "").strip()
    if (
        not candidate
        or candidate in {".", ".."}
        or candidate.startswith("-")
        or not _SAFE_ID_RE.match(candidate)
    ):
        return fallback
    return candidate


def _safe_output_path(workdir: Path, filename: str) -> Path:
    root = workdir.resolve()
    target = (root / filename).resolve()
    if target.parent != root:
        raise ValueError(f"Unsafe output path outside workdir: {filename!r}")
    return target


def _on_timeout(_signum: int, _frame: object) -> None:
    print("REMOTE_TIMEOUT_EXCEEDED", flush=True)
    sys.exit(124)


timeout_s = int(os.environ.get("GPUBOATS_TIMEOUT_SECONDS", "1200"))
signal.signal(signal.SIGALRM, _on_timeout)
signal.alarm(timeout_s)

model_name = os.environ.get("GPUBOATS_MODEL_NAME", "Wan-AI/Wan2.2-TI2V-5B")
num_frames = int(os.environ.get("GPUBOATS_NUM_FRAMES", "49"))
fps = int(os.environ.get("GPUBOATS_FPS", "16"))
width = int(os.environ.get("GPUBOATS_WIDTH", "832"))
height = int(os.environ.get("GPUBOATS_HEIGHT", "480"))

t0 = time.time()
WORKDIR = Path(os.environ.get("GPUBOATS_WORKDIR", "/content"))
input_path = WORKDIR / "prompts.jsonl"

records: list[dict[str, object]] = []
for idx, line in enumerate(input_path.read_text(encoding="utf-8").splitlines(), start=1):
    s = line.strip()
    if not s:
        continue
    if s.startswith("{"):
        records.append(json.loads(s))
    else:
        records.append({"id": f"video-{idx}", "prompt": s})

pip_timeout = min(240, max(60, timeout_s // 2))
try:
    import torch  # type: ignore[import-not-found]
    from diffusers import DiffusionPipeline  # type: ignore[import-not-found]
    from diffusers.utils import export_to_video  # type: ignore[import-not-found]
except ImportError:
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "diffusers==0.33.1",
            "accelerate==1.6.0",
            "imageio[ffmpeg]==2.37.0",
            "safetensors==0.5.3",
        ],
        timeout=pip_timeout,
    )
    import torch  # type: ignore[import-not-found]
    from diffusers import DiffusionPipeline  # type: ignore[import-not-found]
    from diffusers.utils import export_to_video  # type: ignore[import-not-found]

dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
pipe = DiffusionPipeline.from_pretrained(model_name, torch_dtype=dtype, trust_remote_code=False)
if hasattr(pipe, "enable_model_cpu_offload"):
    pipe.enable_model_cpu_offload()

videos: list[dict[str, object]] = []
for rec in records:
    vid_id = _safe_stem(rec.get("id"), f"video-{len(videos) + 1}")
    prompt = str(rec.get("prompt", ""))
    frames = pipe(
        prompt=prompt,
        width=width,
        height=height,
        num_frames=num_frames,
    ).frames[0]
    filename = f"{vid_id}.mp4"
    export_to_video(frames, str(_safe_output_path(WORKDIR, filename)), fps=fps)
    videos.append(
        {"id": vid_id, "prompt": prompt, "frames": num_frames, "fps": fps, "filename": filename}
    )

(WORKDIR / "videos.jsonl").write_text(
    "\n".join(json.dumps(v, ensure_ascii=False) for v in videos) + "\n", encoding="utf-8"
)
manifest = {
    "status": "ok",
    "model_name": model_name,
    "count": len(videos),
    "elapsed_seconds": round(time.time() - t0, 3),
}
(WORKDIR / "manifest.json").write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(json.dumps(manifest, ensure_ascii=False), flush=True)

"""Remote Colab batch AI music generation runner (ACE-Step 1.5 / MiniMax-Music3)."""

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


timeout_s = int(os.environ.get("GPUBOATS_TIMEOUT_SECONDS", "900"))
signal.signal(signal.SIGALRM, _on_timeout)
signal.alarm(timeout_s)

model_name = os.environ.get("GPUBOATS_MODEL_NAME", "ACE-Music/Ace-Step1.5")
duration_seconds = int(os.environ.get("GPUBOATS_DURATION_SECONDS", "30"))
seed = int(os.environ.get("GPUBOATS_SEED", "42"))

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
        records.append({"id": f"track-{idx}", "prompt": s})

try:
    import soundfile as sf  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]
    from diffusers import DiffusionPipeline  # type: ignore[import-not-found]
except ImportError:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "diffusers", "accelerate", "soundfile"]
    )
    import soundfile as sf  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]
    from diffusers import DiffusionPipeline  # type: ignore[import-not-found]

dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
pipe = DiffusionPipeline.from_pretrained(model_name, torch_dtype=dtype, trust_remote_code=False)
if hasattr(pipe, "enable_model_cpu_offload"):
    pipe.enable_model_cpu_offload()

tracks: list[dict[str, object]] = []
gen = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed)

for rec in records:
    track_id = str(rec.get("id", f"track-{len(tracks) + 1}"))
    prompt = str(rec.get("prompt", ""))
    raw_dur = rec.get("duration")
    dur = int(raw_dur) if isinstance(raw_dur, (int, float)) else duration_seconds
    out = pipe(prompt=prompt, audio_length_in_s=float(dur), generator=gen)
    audio = out.audios[0]
    sr = int(getattr(out, "sample_rate", 44100))
    filename = f"{track_id}.wav"
    sf.write(str(WORKDIR / filename), audio, sr)
    tracks.append({"id": track_id, "prompt": prompt, "duration": dur, "filename": filename})

(WORKDIR / "tracks.jsonl").write_text(
    "\n".join(json.dumps(t, ensure_ascii=False) for t in tracks) + "\n", encoding="utf-8"
)
manifest = {
    "status": "ok",
    "model_name": model_name,
    "count": len(tracks),
    "elapsed_seconds": round(time.time() - t0, 3),
}
(WORKDIR / "manifest.json").write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(json.dumps(manifest, ensure_ascii=False), flush=True)

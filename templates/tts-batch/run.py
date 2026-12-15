"""Remote Colab batch neural TTS runner (Qwen3-TTS & Kokoro-82M)."""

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


timeout_s = int(os.environ.get("GPUBOATS_TIMEOUT_SECONDS", "600"))
signal.signal(signal.SIGALRM, _on_timeout)
signal.alarm(timeout_s)

model_name = os.environ.get("GPUBOATS_MODEL_NAME", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")
voice = os.environ.get("GPUBOATS_VOICE", "default")
language = os.environ.get("GPUBOATS_LANGUAGE", "auto")
speed = float(os.environ.get("GPUBOATS_SPEED", "1.0"))

t0 = time.time()
WORKDIR = Path(os.environ.get("GPUBOATS_WORKDIR", "/content"))
input_path = WORKDIR / "texts.jsonl"

records: list[dict[str, object]] = []
for idx, line in enumerate(input_path.read_text(encoding="utf-8").splitlines(), start=1):
    s = line.strip()
    if not s:
        continue
    if s.startswith("{"):
        records.append(json.loads(s))
    else:
        records.append({"id": f"clip-{idx}", "text": s})

pip_timeout = min(240, max(60, timeout_s // 2))
try:
    import soundfile as sf  # type: ignore[import-not-found]
except ImportError:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "soundfile==0.13.1", "numpy==2.2.4"],
        timeout=pip_timeout,
    )
    import soundfile as sf  # type: ignore[import-not-found]

import numpy as np  # type: ignore[import-not-found]

clips: list[dict[str, object]] = []
is_kokoro = "kokoro" in model_name.lower()

if is_kokoro:
    try:
        from kokoro import KPipeline  # type: ignore[import-not-found]
    except ImportError:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "kokoro==0.9.4"],
            timeout=pip_timeout,
        )
        from kokoro import KPipeline  # type: ignore[import-not-found]

    lang_code = "z" if language.lower().startswith("zh") else "a"
    k_voice = "af_heart" if voice == "default" else voice
    pipe = KPipeline(lang_code=lang_code)
    for rec in records:
        clip_id = _safe_stem(rec.get("id"), f"clip-{len(clips) + 1}")
        text = str(rec.get("text", ""))
        chunks = [audio for _, _, audio in pipe(text, voice=k_voice, speed=speed)]
        wav = np.concatenate(chunks) if chunks else np.zeros(2400, dtype=np.float32)
        filename = f"{clip_id}.wav"
        sf.write(str(_safe_output_path(WORKDIR, filename)), wav, 24000)
        clips.append({"id": clip_id, "filename": filename, "sample_rate": 24000})
else:
    try:
        from qwen_tts import Qwen3TTSModel  # type: ignore[import-not-found]
    except ImportError:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "qwen-tts==0.1.1", "accelerate==1.6.0"],
            timeout=pip_timeout,
        )
        from qwen_tts import Qwen3TTSModel  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = Qwen3TTSModel.from_pretrained(model_name, device_map=dev, dtype=dtype)
    speaker = "Vivian" if voice == "default" else voice
    lang_arg = "Auto" if language == "auto" else language
    for rec in records:
        clip_id = _safe_stem(rec.get("id"), f"clip-{len(clips) + 1}")
        text = str(rec.get("text", ""))
        wavs, sr = model.generate_custom_voice(text=text, language=lang_arg, speaker=speaker)
        filename = f"{clip_id}.wav"
        sf.write(str(_safe_output_path(WORKDIR, filename)), wavs[0], int(sr))
        clips.append({"id": clip_id, "filename": filename, "sample_rate": int(sr)})

(WORKDIR / "clips.jsonl").write_text(
    "\n".join(json.dumps(c, ensure_ascii=False) for c in clips) + "\n", encoding="utf-8"
)
manifest = {
    "status": "ok",
    "model_name": model_name,
    "count": len(clips),
    "elapsed_seconds": round(time.time() - t0, 3),
}
(WORKDIR / "manifest.json").write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(json.dumps(manifest, ensure_ascii=False), flush=True)

"""Remote Colab Whisper transcription runner (pinned faster-whisper, signal.alarm timeout)."""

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

model_size = os.environ.get("GPUBOATS_MODEL_SIZE", "large-v3-turbo")
language = os.environ.get("GPUBOATS_LANGUAGE") or None
beam_size = int(os.environ.get("GPUBOATS_BEAM_SIZE", "5"))
vad_filter = os.environ.get("GPUBOATS_VAD_FILTER", "true").lower() == "true"

t0 = time.time()
pip_timeout = min(180, max(30, timeout_s // 2))
try:
    import faster_whisper  # noqa: F401
except ImportError:
    print("Installing pinned faster-whisper==1.1.1 ...", flush=True)
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "faster-whisper==1.1.1"],
        timeout=pip_timeout,
    )

import torch
from faster_whisper import WhisperModel

device = "cuda" if torch.cuda.is_available() else "cpu"
compute_type = "float16" if device == "cuda" else "int8"
print(f"Loading faster-whisper {model_size} on {device} ({compute_type})...", flush=True)

model = WhisperModel(model_size, device=device, compute_type=compute_type)
WORKDIR = Path(os.environ.get("GPUBOATS_WORKDIR", "/content"))
input_file = WORKDIR / "input.mp3"
segments_iter, info = model.transcribe(
    str(input_file),
    language=language,
    beam_size=beam_size,
    vad_filter=vad_filter,
)


def _fmt_srt_time(seconds: float) -> str:
    ms_total = int(round(seconds * 1000))
    hrs, rem = divmod(ms_total, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


jsonl_path = WORKDIR / "transcript.jsonl"
srt_path = WORKDIR / "transcript.srt"
count = 0

with (
    jsonl_path.open("w", encoding="utf-8") as jf,
    srt_path.open("w", encoding="utf-8") as sf,
):
    for seg in segments_iter:
        count += 1
        rec = {
            "id": count,
            "start": round(float(seg.start), 3),
            "end": round(float(seg.end), 3),
            "text": seg.text.strip(),
        }
        jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        sf.write(
            f"{count}\n"
            f"{_fmt_srt_time(float(seg.start))} --> {_fmt_srt_time(float(seg.end))}\n"
            f"{rec['text']}\n\n"
        )

manifest = {
    "status": "ok",
    "model_size": model_size,
    "device": device,
    "compute_type": compute_type,
    "detected_language": getattr(info, "language", language),
    "duration_seconds": round(float(getattr(info, "duration", 0.0)), 3),
    "segment_count": count,
    "elapsed_seconds": round(time.time() - t0, 3),
}
(WORKDIR / "manifest.json").write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(json.dumps(manifest, ensure_ascii=False), flush=True)

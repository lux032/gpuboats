"""Remote Colab GPU/CPU smoke test with signal.alarm self-timeout."""

from __future__ import annotations

import json
import os
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path


def _on_timeout(_signum: int, _frame: object) -> None:
    print("REMOTE_TIMEOUT_EXCEEDED", flush=True)
    sys.exit(124)


timeout_s = int(os.environ.get("GPUBOATS_TIMEOUT_SECONDS", "180"))
signal.signal(signal.SIGALRM, _on_timeout)
signal.alarm(timeout_s)

t0 = time.time()
gpu_info = "none"
try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        text=True,
        timeout=15,
    ).strip()
    gpu_info = out or "none"
except Exception as exc:
    gpu_info = f"unavailable ({type(exc).__name__})"

cuda_available = False
torch_version = "not_installed"
try:
    import torch

    torch_version = str(torch.__version__)
    cuda_available = bool(torch.cuda.is_available())
except Exception:
    pass

result = {
    "status": "ok",
    "python": platform.python_version(),
    "gpu_info": gpu_info,
    "torch_version": torch_version,
    "cuda_available": cuda_available,
    "elapsed_seconds": round(time.time() - t0, 3),
}
WORKDIR = Path(os.environ.get("GPUBOATS_WORKDIR", "/content"))
(WORKDIR / "smoke_result.json").write_text(
    json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(json.dumps(result, ensure_ascii=False), flush=True)

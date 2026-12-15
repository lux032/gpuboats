"""Remote Colab tiered MoE batch inference runner (Strata / Magnitude VRAM+RAM+SSD)."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


def _on_timeout(_signum: int, _frame: object) -> None:
    print("REMOTE_TIMEOUT_EXCEEDED", flush=True)
    sys.exit(124)


timeout_s = int(os.environ.get("GPUBOATS_TIMEOUT_SECONDS", "1200"))
signal.signal(signal.SIGALRM, _on_timeout)
signal.alarm(timeout_s)

model_name = os.environ.get("GPUBOATS_MODEL_NAME", "strata-engine/Qwen4-35B-A3B-Strata")
engine = os.environ.get("GPUBOATS_ENGINE", "strata").strip().lower()
pack = os.environ.get("GPUBOATS_PACK", "balanced").strip().lower()
max_tokens = int(os.environ.get("GPUBOATS_MAX_TOKENS", "512"))
temperature = float(os.environ.get("GPUBOATS_TEMPERATURE", "0.3"))
system_prompt = os.environ.get("GPUBOATS_SYSTEM_PROMPT", "").strip()

if engine not in {"strata", "magnitude"}:
    raise ValueError(f"Unsupported tiered engine: {engine!r}")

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
        records.append({"id": f"row-{idx}", "prompt": s})


_ALLOWED_INSTALLER_HOSTS = frozenset(
    {
        "github.com",
        "objects.githubusercontent.com",
        "releases.githubusercontent.com",
        "magnitude.dev",
    }
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(  # type: ignore[override]
        self, req: object, fp: object, code: int, msg: str, headers: object, newurl: str
    ) -> None:
        raise urllib.error.HTTPError(
            str(getattr(req, "full_url", "")),
            code,
            f"HTTP {code} redirect blocked for pinned installer download",
            headers,  # type: ignore[arg-type]
            fp,  # type: ignore[arg-type]
        )


def _ensure_engine_binary(name: str) -> str:
    for candidate in (
        shutil.which(name),
        str(Path.home() / ".local" / "bin" / name),
        str(Path.home() / ".cargo" / "bin" / name),
        f"/usr/local/bin/{name}",
    ):
        if candidate and Path(candidate).exists():
            return candidate

    # Fail closed by default (Pi P1-3): NEVER execute unverified mutable `releases/latest`
    # install scripts. Only allow bootstrap when operator explicitly pins an immutable HTTPS URL
    # AND exact 64-hex SHA-256 checksum via env vars.
    pinned_url = os.environ.get("GPUBOATS_TIERED_INSTALLER_URL", "").strip()
    expected_sha = os.environ.get("GPUBOATS_TIERED_INSTALLER_SHA256", "").strip().lower()
    if not pinned_url or not expected_sha:
        raise RuntimeError(
            f"Pre-installed '{name}' binary not found on runtime. "
            "Unverified remote install.sh execution is disabled for supply-chain safety; "
            "pre-install the binary in the runtime image or explicitly provide pinned "
            "GPUBOATS_TIERED_INSTALLER_URL + GPUBOATS_TIERED_INSTALLER_SHA256."
        )
    if not _SHA256_RE.match(expected_sha):
        raise ValueError("GPUBOATS_TIERED_INSTALLER_SHA256 must be a 64-char lowercase hex SHA-256")
    parsed = urllib.parse.urlparse(pinned_url)
    host = (parsed.hostname or "").lower()
    if (
        parsed.scheme.lower() != "https"
        or host not in _ALLOWED_INSTALLER_HOSTS
        or "/releases/latest" in parsed.path
    ):
        raise ValueError(
            "GPUBOATS_TIERED_INSTALLER_URL must be an immutable https:// URL on an allowlisted "
            "host and must not reference '/releases/latest'"
        )

    print(f"Downloading SHA-256 pinned installer for {name} ...", flush=True)
    opener = urllib.request.build_opener(_NoRedirectHandler)
    req = urllib.request.Request(pinned_url, headers={"User-Agent": "gpu-boats/1.0"})
    with opener.open(req, timeout=60) as resp:
        script_bytes = resp.read(2 * 1024 * 1024 + 1)
    if len(script_bytes) > 2 * 1024 * 1024:
        raise ValueError("Pinned installer script exceeds 2 MiB safety limit")
    actual_sha = hashlib.sha256(script_bytes).hexdigest()
    if not hmac.compare_digest(actual_sha, expected_sha):
        raise RuntimeError(
            f"Installer SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
        )

    with tempfile.NamedTemporaryFile(suffix=".sh", delete=False) as tf:
        installer_path = tf.name
        tf.write(script_bytes)
    try:
        os.chmod(installer_path, 0o600)
        subprocess.run(["sh", installer_path], check=True)
    finally:
        Path(installer_path).unlink(missing_ok=True)

    for candidate in (
        shutil.which(name),
        str(Path.home() / ".local" / "bin" / name),
        str(Path.home() / ".cargo" / "bin" / name),
        f"/usr/local/bin/{name}",
    ):
        if candidate and Path(candidate).exists():
            return candidate
    raise RuntimeError(f"Failed to locate '{name}' binary after verified installation")


def _wait_ready(url: str, deadline: float) -> None:
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(1.5)
    raise TimeoutError(f"Tiered inference engine did not become ready at {url}")


binary = _ensure_engine_binary(engine)
if engine == "strata":
    base_url = "http://127.0.0.1:8080/v1"
    health_url = "http://127.0.0.1:8080/health"
    cmd = [binary, "serve", "--host", "127.0.0.1", "--port", "8080", "--model", model_name]
    if pack in {"balanced", "compact", "ultra"}:
        cmd.extend(["--pack", pack])
else:
    base_url = "http://127.0.0.1:10100/inference/v1"
    health_url = "http://127.0.0.1:10100/inference/v1/models"
    cmd = [binary, "serve", "--model", model_name]

print(f"Starting {engine} loopback server for {model_name} (pack={pack}) ...", flush=True)
proc = subprocess.Popen(cmd, start_new_session=True)

responses: list[dict[str, object]] = []
try:
    _wait_ready(health_url, deadline=time.time() + min(600, max(120, timeout_s // 2)))
    for rec in records:
        row_id = str(rec.get("id", f"row-{len(responses) + 1}"))
        prompt = str(rec.get("prompt", ""))
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = json.dumps(
            {
                "model": model_name,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = ""
        choices = data.get("choices") or []
        if choices:
            text = str((choices[0].get("message") or {}).get("content", "")).strip()
        responses.append({"id": row_id, "prompt": prompt, "response": text})
finally:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()

out_lines = [json.dumps(r, ensure_ascii=False) for r in responses]
(WORKDIR / "responses.jsonl").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
manifest = {
    "status": "ok",
    "engine": engine,
    "pack": pack,
    "model_name": model_name,
    "count": len(responses),
    "elapsed_seconds": round(time.time() - t0, 3),
}
(WORKDIR / "manifest.json").write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(json.dumps(manifest, ensure_ascii=False), flush=True)

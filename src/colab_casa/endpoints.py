"""Scale-to-Zero On-Demand Model Endpoint Manager (loopback worker + idle reaper)."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import math
import os
import secrets
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from colab_casa.config import Settings
from colab_casa.models import (
    ChatMessage,
    EndpointChatChoice,
    EndpointChatRequest,
    EndpointChatResponse,
    EndpointEmbeddingItem,
    EndpointEmbeddingsRequest,
    EndpointEmbeddingsResponse,
    EndpointRerankRequest,
    EndpointRerankResponse,
    EndpointRerankResult,
    ModelEndpointRecord,
)
from colab_casa.providers.base import ComputeProvider
from colab_casa.providers.registry import ProviderRegistry
from colab_casa.storage import Storage, now_ms

MAX_RESPONSE_BYTES = 16 * 1024 * 1024  # 16 MB hard cap on downloaded inference JSON
_REMOTE_TMP = "/tmp"  # noqa: S108 - remote Colab container ephemeral path
_CU_RATE_PER_HR: dict[str, float] = {
    "CPU": 0.10,
    "T4": 1.96,
    "L4": 4.82,
    "G4": 5.50,
    "A100": 11.77,
    "H100": 22.00,
}


class EndpointError(Exception):
    def __init__(
        self,
        error_code: str,
        message: str,
        *,
        status_code: int = 400,
        retry_after: int | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.status_code = status_code
        self.retry_after = retry_after


def _resolve_endpoint_engine(ep: ModelEndpointRecord) -> str:
    if ep.engine != "auto":
        return ep.engine
    low = ep.model_name.lower()
    if "strata" in low or "qwen4-35b-a3b" in low:
        return "strata"
    if "magnitude" in low:
        return "magnitude"
    return "vllm"


def _build_remote_worker_script(ep: ModelEndpointRecord) -> str:
    """Generate a loopback-only (127.0.0.1) model worker script for Managed Runtime."""
    model_json = json.dumps(ep.model_name)
    rev_json = json.dumps(ep.model_revision)
    quant_json = json.dumps(ep.quantization)
    cap_json = json.dumps(ep.capability)
    engine_json = json.dumps(_resolve_endpoint_engine(ep))
    port = ep.worker_port
    lines = [
        '"""Colab.casa ephemeral loopback-only model worker (never binds 0.0.0.0)."""',
        "import json, os, shutil, signal, subprocess, sys, tempfile, time, urllib.request",
        "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer",
        "from pathlib import Path",
        "",
        f"TOKEN_FILE = Path('{_REMOTE_TMP}/.casa_ep_token')",
        "if not TOKEN_FILE.exists():",
        "    raise RuntimeError('Missing worker token file')",
        "WORKER_TOKEN = TOKEN_FILE.read_text(encoding='utf-8').strip()",
        "TOKEN_FILE.unlink(missing_ok=True)",
        "",
        f"CAPABILITY = {cap_json}",
        f"ENGINE = {engine_json}",
        f"MODEL_NAME = {model_json}",
        f"MODEL_REV = {rev_json}",
        f"QUANT = {quant_json}",
        f"PORT = {port}",
        "_model = None",
        "_engine_proc = None",
        "_engine_base_url = None",
        "",
        "def _ensure_tiered_binary(name):",
        "    existing = shutil.which(name)",
        "    if existing:",
        "        return existing",
        "    installer_url = (",
        "        'https://github.com/Niko1221/Strata/releases/latest/download/install.sh'",
        "        if name == 'strata' else 'https://magnitude.dev/install.sh'",
        "    )",
        "    with tempfile.NamedTemporaryFile(suffix='.sh', delete=False) as tf:",
        "        ipath = tf.name",
        "    try:",
        "        req = urllib.request.Request(installer_url, headers={'User-Agent': 'colab-casa'})",
        "        with urllib.request.urlopen(req, timeout=60) as resp:",
        "            Path(ipath).write_bytes(resp.read())",
        "        subprocess.run(['sh', ipath], check=True)",
        "    finally:",
        "        Path(ipath).unlink(missing_ok=True)",
        "    for cand in (shutil.which(name), str(Path.home() / '.local/bin' / name),",
        "                 str(Path.home() / '.cargo/bin' / name), f'/usr/local/bin/{name}'):",
        "        if cand and Path(cand).exists():",
        "            return cand",
        "    raise RuntimeError(f'Missing {name} binary after install')",
        "",
        "def _load_model():",
        "    global _model, _engine_proc, _engine_base_url",
        "    if _model is not None or _engine_base_url is not None:",
        "        return _model",
        "    if CAPABILITY in ('embedding', 'rerank'):",
        "        try:",
        "            import sentence_transformers",
        "        except ImportError:",
        "            subprocess.check_call(",
        "                [sys.executable, '-m', 'pip', 'install', '-q',",
        "                 'sentence-transformers==3.4.1']",
        "            )",
        "        import torch",
        "        dev = 'cuda' if torch.cuda.is_available() else 'cpu'",
        "        if CAPABILITY == 'embedding':",
        "            from sentence_transformers import SentenceTransformer",
        "            _model = SentenceTransformer(",
        "                MODEL_NAME, revision=MODEL_REV, device=dev, trust_remote_code=False",
        "            )",
        "        else:",
        "            from sentence_transformers import CrossEncoder",
        "            _model = CrossEncoder(",
        "                MODEL_NAME, revision=MODEL_REV, device=dev, trust_remote_code=False",
        "            )",
        "    elif ENGINE in ('strata', 'magnitude'):",
        "        binary = _ensure_tiered_binary(ENGINE)",
        "        if ENGINE == 'strata':",
        "            pack = 'compact' if QUANT == 'awq' else 'balanced'",
        "            cmd = [binary, 'serve', '--host', '127.0.0.1', '--port', '8080',",
        "                   '--model', MODEL_NAME, '--pack', pack]",
        "            health_url = 'http://127.0.0.1:8080/health'",
        "            _engine_base_url = 'http://127.0.0.1:8080/v1'",
        "        else:",
        "            cmd = [binary, 'serve', '--model', MODEL_NAME]",
        "            health_url = 'http://127.0.0.1:10100/inference/v1/models'",
        "            _engine_base_url = 'http://127.0.0.1:10100/inference/v1'",
        "        _engine_proc = subprocess.Popen(cmd, start_new_session=True)",
        "        deadline = time.time() + 420",
        "        while time.time() < deadline:",
        "            try:",
        "                with urllib.request.urlopen(health_url, timeout=3) as r:",
        "                    if r.status == 200:",
        "                        break",
        "            except Exception:",
        "                time.sleep(1.5)",
        "        else:",
        "            raise TimeoutError(f'{ENGINE} loopback server did not become ready')",
        "    else:",
        "        try:",
        "            import vllm",
        "        except ImportError:",
        "            subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'vllm'])",
        "        from vllm import LLM",
        "        kwargs = {'model': MODEL_NAME, 'trust_remote_code': False}",
        "        if MODEL_REV:",
        "            kwargs['revision'] = MODEL_REV",
        "        if QUANT in ('awq', 'fp8'):",
        "            kwargs['quantization'] = QUANT",
        "        _model = LLM(**kwargs)",
        "    return _model",
        "",
        "class Handler(BaseHTTPRequestHandler):",
        "    def log_message(self, fmt, *args):",
        "        return",
        "    def _send(self, code, obj):",
        "        raw = json.dumps(obj, ensure_ascii=False).encode('utf-8')",
        "        self.send_response(code)",
        "        self.send_header('Content-Type', 'application/json')",
        "        self.send_header('Content-Length', str(len(raw)))",
        "        self.end_headers()",
        "        self.wfile.write(raw)",
        "    def do_GET(self):",
        "        if self.headers.get('X-Worker-Token') != WORKER_TOKEN:",
        "            self._send(403, {'error': 'forbidden'})",
        "            return",
        "        if self.path == '/healthz':",
        "            self._send(200, {'status': 'ok', 'model': MODEL_NAME, 'engine': ENGINE})",
        "            return",
        "        self._send(404, {'error': 'not_found'})",
        "    def do_POST(self):",
        "        if self.headers.get('X-Worker-Token') != WORKER_TOKEN:",
        "            self._send(403, {'error': 'forbidden'})",
        "            return",
        "        length = int(self.headers.get('Content-Length', '0'))",
        "        body = json.loads(self.rfile.read(length).decode('utf-8'))",
        "        m = _load_model()",
        "        if self.path == '/embeddings':",
        "            texts = body['input']",
        "            if isinstance(texts, str):",
        "                texts = [texts]",
        "            norm = bool(body.get('normalize', True))",
        "            vecs = m.encode(texts, normalize_embeddings=norm, show_progress_bar=False)",
        "            data = [{'object': 'embedding', 'index': i, 'embedding': v.tolist()}",
        "                    for i, v in enumerate(vecs)]",
        "            usage = {'prompt_tokens': len(texts), 'total_tokens': len(texts)}",
        "            self._send(200, {'object': 'list', 'model': MODEL_NAME,",
        "                             'data': data, 'usage': usage})",
        "            return",
        "        if self.path == '/rerank':",
        "            query = body['query']",
        "            docs = body['documents']",
        "            scores = m.predict([(query, d) for d in docs])",
        "            ranked = sorted(enumerate(scores), key=lambda x: float(x[1]), reverse=True)",
        "            top_n = body.get('top_n') or len(ranked)",
        "            results = []",
        "            for idx, sc in ranked[:top_n]:",
        "                item = {'index': idx, 'relevance_score': float(sc)}",
        "                if body.get('return_documents'):",
        "                    item['document'] = {'text': docs[idx]}",
        "                results.append(item)",
        "            self._send(200, {'model': MODEL_NAME, 'results': results})",
        "            return",
        "        if self.path == '/chat/completions':",
        "            if _engine_base_url is not None:",
        "                payload = json.dumps({",
        "                    'model': MODEL_NAME,",
        "                    'messages': body['messages'],",
        "                    'max_tokens': int(body.get('max_tokens', 512)),",
        "                    'temperature': float(body.get('temperature', 0.7)),",
        "                }).encode('utf-8')",
        "                req = urllib.request.Request(",
        "                    f'{_engine_base_url}/chat/completions',",
        "                    data=payload,",
        "                    headers={'Content-Type': 'application/json'},",
        "                    method='POST',",
        "                )",
        "                with urllib.request.urlopen(req, timeout=300) as resp:",
        "                    self._send(200, json.loads(resp.read().decode('utf-8')))",
        "                return",
        "            from vllm import SamplingParams",
        "            msgs = body['messages']",
        "            prompt = '\\n'.join(f\"{x['role']}: {x['content']}\" for x in msgs)",
        "            prompt += '\\nassistant:'",
        "            sp = SamplingParams(",
        "                max_tokens=int(body.get('max_tokens', 512)),",
        "                temperature=float(body.get('temperature', 0.7)),",
        "            )",
        "            outs = m.generate([prompt], sp)",
        "            text = outs[0].outputs[0].text.strip()",
        "            pt = len(prompt.split())",
        "            ct = len(text.split())",
        "            choice = {'index': 0, 'message': {'role': 'assistant', 'content': text},",
        "                      'finish_reason': 'stop'}",
        "            self._send(200, {",
        "                'id': f'chatcmpl-{int(time.time())}',",
        "                'object': 'chat.completion',",
        "                'created': int(time.time()),",
        "                'model': MODEL_NAME,",
        "                'choices': [choice],",
        "                'usage': {'prompt_tokens': pt, 'completion_tokens': ct,",
        "                          'total_tokens': pt + ct},",
        "            })",
        "            return",
        "        self._send(404, {'error': 'not_found'})",
        "",
        "_load_model()",
        "srv = ThreadingHTTPServer(('127.0.0.1', PORT), Handler)",
        "try:",
        "    srv.serve_forever()",
        "finally:",
        "    if _engine_proc is not None:",
        "        try:",
        "            os.killpg(os.getpgid(_engine_proc.pid), signal.SIGTERM)",
        "        except Exception:",
        "            _engine_proc.terminate()",
    ]
    return "\n".join(lines) + "\n"


def _deterministic_mock_embedding(text: str, dim: int = 384) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    raw = [((digest[i % len(digest)] + i * 17) % 256 - 128) / 128.0 for i in range(dim)]
    norm = math.sqrt(sum(x * x for x in raw)) or 1.0
    return [round(x / norm, 6) for x in raw]


class EndpointManager:
    """Manages Scale-to-Zero endpoint cold start, warm reuse, and idle reaping."""

    def __init__(
        self,
        settings: Settings,
        storage: Storage,
        providers: ProviderRegistry,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.providers = providers
        self._locks: dict[str, asyncio.Lock] = {}
        self._worker_tokens: dict[str, str] = {}
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    def _lock_for(self, endpoint_id: str) -> asyncio.Lock:
        lock = self._locks.get(endpoint_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[endpoint_id] = lock
        return lock

    async def _provider_for_endpoint(self, ep: ModelEndpointRecord) -> ComputeProvider:
        acc = await self.storage.get_account(ep.account_id)
        if acc is None:
            raise EndpointError(
                "NOT_FOUND", f"Account '{ep.account_id}' not found", status_code=404
            )
        if not self.providers.has(acc.provider):
            raise EndpointError(
                "PROVIDER_NOT_AVAILABLE",
                f"Provider '{acc.provider}' is not registered",
                status_code=501,
            )
        return self.providers.get(acc.provider)

    async def wake(self, endpoint_id: str) -> ModelEndpointRecord:
        """Ensure endpoint runtime is warm (single-flight cold start)."""
        async with self._lock_for(endpoint_id):
            ep = await self.storage.get_endpoint(endpoint_id)
            if ep is None:
                raise EndpointError(
                    "NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404
                )
            if ep.state == "warm" and ep.provider_runtime_id:
                return ep

            acc_active = await self.storage.count_active_endpoints(account_id=ep.account_id)
            if acc_active >= self.settings.max_warm_endpoints_per_account:
                raise EndpointError(
                    "ENDPOINT_CAPACITY_EXCEEDED",
                    f"Account '{ep.account_id}' reached max warm endpoints "
                    f"({self.settings.max_warm_endpoints_per_account}). "
                    "Sleep another endpoint first.",
                    status_code=503,
                    retry_after=30,
                )
            total_active = await self.storage.count_active_endpoints()
            if total_active >= self.settings.max_total_warm_endpoints:
                raise EndpointError(
                    "GLOBAL_ENDPOINT_CAPACITY_EXCEEDED",
                    f"Control Plane reached max total warm endpoints "
                    f"({self.settings.max_total_warm_endpoints}).",
                    status_code=503,
                    retry_after=30,
                )

            provider = await self._provider_for_endpoint(ep)
            session_name = f"ep-{ep.id}-{secrets.token_hex(4)}"
            req_job_id = f"ep-{ep.id}-boot-{uuid.uuid4().hex[:8]}"
            await self.storage.update_endpoint_state(
                ep.id,
                state="warming",
                session_name=session_name,
                clear_error=True,
                bump_epoch=True,
            )

            try:
                provider_rt_id = await provider.create_runtime(
                    ep.account_id,
                    session_name,
                    ep.accelerator,
                    job_id=req_job_id,
                )
                worker_token = secrets.token_urlsafe(32)
                self._worker_tokens[ep.id] = worker_token

                if provider.capabilities().name != "mock":
                    await self._bootstrap_remote_worker(
                        provider, ep, session_name, worker_token, req_job_id
                    )

                now = now_ms()
                updated = await self.storage.update_endpoint_state(
                    ep.id,
                    state="warm",
                    provider_runtime_id=provider_rt_id,
                    session_name=session_name,
                    warmed_at=now,
                    last_invoked_at=now,
                    last_health_at=now,
                    health_failures=0,
                    clear_error=True,
                )
                rate = _CU_RATE_PER_HR.get(ep.accelerator, 1.96)
                await self.storage.add_endpoint_daily_cu(ep.id, round(rate * (2.0 / 60.0), 4))
                if updated is None:
                    raise RuntimeError("Endpoint disappeared during wake")
                return updated
            except Exception as exc:
                await self.storage.update_endpoint_state(
                    ep.id,
                    state="error",
                    clear_runtime=True,
                    last_error=str(exc)[:500],
                )
                raise EndpointError(
                    "ENDPOINT_WAKE_FAILED",
                    f"Failed to warm endpoint '{ep.id}': {exc}",
                    status_code=502,
                ) from exc

    async def _bootstrap_remote_worker(
        self,
        provider: ComputeProvider,
        ep: ModelEndpointRecord,
        session_name: str,
        worker_token: str,
        job_id: str,
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="casa-ep-") as tmp:
            tmp_dir = Path(tmp)
            tok_file = tmp_dir / "token"
            tok_file.write_text(worker_token, encoding="utf-8")
            os.chmod(tok_file, 0o600)
            await provider.upload(
                ep.account_id,
                session_name,
                tok_file,
                f"{_REMOTE_TMP}/.casa_ep_token",
                job_id=job_id,
            )
            worker_file = tmp_dir / "worker.py"
            worker_file.write_text(_build_remote_worker_script(ep), encoding="utf-8")
            await provider.upload(
                ep.account_id,
                session_name,
                worker_file,
                f"{_REMOTE_TMP}/casa_ep_worker.py",
                job_id=job_id,
            )
            launcher = tmp_dir / "start.py"
            launcher.write_text(
                "import subprocess, time, urllib.request\n"
                f"logf = open('{_REMOTE_TMP}/casa_ep_worker.log', 'ab')\n"
                f"subprocess.Popen(['setsid', 'python3', '{_REMOTE_TMP}/casa_ep_worker.py'], "
                "stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)\n"
                "for _ in range(180):\n"
                "    try:\n"
                f"        req = urllib.request.Request('http://127.0.0.1:{ep.worker_port}/healthz',"
                f" headers={{'X-Worker-Token': {worker_token!r}}})\n"
                "        with urllib.request.urlopen(req, timeout=2) as r:\n"
                "            if r.status == 200:\n"
                "                print('WORKER_READY')\n"
                "                raise SystemExit(0)\n"
                "    except Exception:\n"
                "        time.sleep(1)\n"
                "raise SystemExit(1)\n",
                encoding="utf-8",
            )
            res = await provider.execute_script(
                ep.account_id, session_name, launcher, job_id=job_id, timeout_seconds=240
            )
            if res.returncode != 0:
                raise RuntimeError(f"Remote worker bootstrap exited {res.returncode}")

    async def sleep(self, endpoint_id: str) -> ModelEndpointRecord:
        """Stop remote runtime and return endpoint to sleeping (0 CU)."""
        async with self._lock_for(endpoint_id):
            ep = await self.storage.get_endpoint(endpoint_id)
            if ep is None:
                raise EndpointError(
                    "NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404
                )
            target = ep.provider_runtime_id or ep.session_name
            if target:
                await self.storage.update_endpoint_state(ep.id, state="stopping")
                with contextlib.suppress(Exception):
                    provider = await self._provider_for_endpoint(ep)
                    await provider.stop_runtime(
                        ep.account_id, target, job_id=f"ep-{ep.id}-sleep"
                    )
            self._worker_tokens.pop(ep.id, None)
            updated = await self.storage.update_endpoint_state(
                ep.id,
                state="sleeping",
                clear_runtime=True,
                clear_error=True,
            )
            if updated is None:
                raise RuntimeError("Endpoint disappeared during sleep")
            return updated

    async def _invoke_remote_json(
        self,
        ep: ModelEndpointRecord,
        path: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Send JSON to remote loopback worker and download raw JSON response (never via stdout)."""
        provider = await self._provider_for_endpoint(ep)
        req_id = uuid.uuid4().hex[:10]
        job_id = f"ep-{ep.id}-{req_id}"
        token = self._worker_tokens.get(ep.id, "")
        remote_req = f"{_REMOTE_TMP}/casa_ep_req_{req_id}.json"
        remote_resp = f"{_REMOTE_TMP}/casa_ep_resp_{req_id}.json"
        session = ep.session_name or ep.id

        with tempfile.TemporaryDirectory(prefix="casa-ep-call-") as tmp:
            tmp_dir = Path(tmp)
            req_file = tmp_dir / "req.json"
            req_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            await provider.upload(ep.account_id, session, req_file, remote_req, job_id=job_id)

            caller = tmp_dir / "call.py"
            caller.write_text(
                "import urllib.request, pathlib\n"
                f"data = pathlib.Path({remote_req!r}).read_bytes()\n"
                f"hdrs = {{'Content-Type': 'application/json', 'X-Worker-Token': {token!r}}}\n"
                f"url = 'http://127.0.0.1:{ep.worker_port}{path}'\n"
                "req = urllib.request.Request(url, data=data, headers=hdrs, method='POST')\n"
                "with urllib.request.urlopen(req, timeout=120) as r:\n"
                f"    pathlib.Path({remote_resp!r}).write_bytes(r.read())\n"
                f"pathlib.Path({remote_req!r}).unlink(missing_ok=True)\n",
                encoding="utf-8",
            )
            res = await provider.execute_script(
                ep.account_id,
                session,
                caller,
                job_id=job_id,
                timeout_seconds=150,
            )
            if res.returncode != 0:
                raise EndpointError(
                    "ENDPOINT_INVOKE_FAILED",
                    f"Remote worker call failed (rc={res.returncode})",
                    status_code=502,
                )

            local_resp = tmp_dir / "resp.json"
            dl = await provider.download(
                ep.account_id, session, remote_resp, local_resp, job_id=job_id
            )
            if dl.returncode != 0 or not local_resp.exists():
                raise EndpointError(
                    "ENDPOINT_RESPONSE_MISSING",
                    "Failed to download inference response from runtime",
                    status_code=502,
                )
            if local_resp.stat().st_size > MAX_RESPONSE_BYTES:
                raise EndpointError(
                    "RESPONSE_TOO_LARGE",
                    f"Inference response exceeds {MAX_RESPONSE_BYTES} byte limit",
                    status_code=502,
                )
            return dict(json.loads(local_resp.read_text(encoding="utf-8")))

    async def _ensure_warm_for_invoke(
        self, endpoint_id: str, *, expected_cap: str, wait: bool
    ) -> ModelEndpointRecord:
        ep = await self.storage.get_endpoint(endpoint_id)
        if ep is None:
            raise EndpointError(
                "NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404
            )
        if ep.capability != expected_cap:
            raise EndpointError(
                "CAPABILITY_MISMATCH",
                f"Endpoint '{ep.id}' has capability '{ep.capability}', expected '{expected_cap}'",
                status_code=400,
            )
        if ep.state != "warm":
            if not wait:
                task = asyncio.create_task(self.wake(ep.id))
                self._bg_tasks.add(task)
                task.add_done_callback(self._bg_tasks.discard)
                raise EndpointError(
                    "ENDPOINT_WARMING",
                    f"Endpoint '{ep.id}' is waking up; retry after 45s or pass wait=true",
                    status_code=503,
                    retry_after=45,
                )
            ep = await self.wake(ep.id)
        await self.storage.update_endpoint_state(ep.id, state="warm", last_invoked_at=now_ms())
        return ep

    async def invoke_embeddings(
        self, endpoint_id: str, req: EndpointEmbeddingsRequest
    ) -> EndpointEmbeddingsResponse:
        ep = await self._ensure_warm_for_invoke(
            endpoint_id, expected_cap="embedding", wait=req.wait
        )
        provider = await self._provider_for_endpoint(ep)
        texts = [req.input] if isinstance(req.input, str) else list(req.input)
        if provider.capabilities().name == "mock":
            items = [
                EndpointEmbeddingItem(index=i, embedding=_deterministic_mock_embedding(t))
                for i, t in enumerate(texts)
            ]
            pt = sum(len(t.split()) for t in texts)
            return EndpointEmbeddingsResponse(
                model=ep.model_name,
                data=items,
                usage={"prompt_tokens": pt, "total_tokens": len(texts)},
            )
        raw = await self._invoke_remote_json(
            ep, "/embeddings", {"input": texts, "normalize": req.normalize}
        )
        return EndpointEmbeddingsResponse.model_validate(raw)

    async def invoke_rerank(
        self, endpoint_id: str, req: EndpointRerankRequest
    ) -> EndpointRerankResponse:
        ep = await self._ensure_warm_for_invoke(
            endpoint_id, expected_cap="rerank", wait=req.wait
        )
        provider = await self._provider_for_endpoint(ep)
        if provider.capabilities().name == "mock":
            q_terms = set(req.query.lower().split())
            scored: list[tuple[int, float]] = []
            for idx, doc in enumerate(req.documents):
                d_terms = set(doc.lower().split())
                overlap = len(q_terms & d_terms)
                score = round((overlap + 0.1) / (len(q_terms) + 1.0), 6)
                scored.append((idx, score))
            scored.sort(key=lambda x: x[1], reverse=True)
            top_n = req.top_n or len(scored)
            results = [
                EndpointRerankResult(
                    index=idx,
                    relevance_score=sc,
                    document={"text": req.documents[idx]} if req.return_documents else None,
                )
                for idx, sc in scored[:top_n]
            ]
            return EndpointRerankResponse(model=ep.model_name, results=results)
        raw = await self._invoke_remote_json(
            ep,
            "/rerank",
            {
                "query": req.query,
                "documents": req.documents,
                "top_n": req.top_n,
                "return_documents": req.return_documents,
            },
        )
        return EndpointRerankResponse.model_validate(raw)

    async def invoke_chat(
        self, endpoint_id: str, req: EndpointChatRequest
    ) -> EndpointChatResponse:
        ep = await self._ensure_warm_for_invoke(endpoint_id, expected_cap="llm", wait=req.wait)
        provider = await self._provider_for_endpoint(ep)
        if provider.capabilities().name == "mock":
            last_user = next(
                (m.content for m in reversed(req.messages) if m.role == "user"),
                req.messages[-1].content,
            )
            reply = f"[mock {ep.model_name}] Received: {last_user[:160]}"
            return EndpointChatResponse(
                id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
                created=int(time.time()),
                model=ep.model_name,
                choices=[
                    EndpointChatChoice(
                        index=0,
                        message=ChatMessage(role="assistant", content=reply),
                        finish_reason="stop",
                    )
                ],
                usage={
                    "prompt_tokens": len(last_user.split()),
                    "completion_tokens": len(reply.split()),
                    "total_tokens": len(last_user.split()) + len(reply.split()),
                },
            )
        raw = await self._invoke_remote_json(
            ep,
            "/chat/completions",
            {
                "messages": [m.model_dump() for m in req.messages],
                "max_tokens": req.max_tokens,
                "temperature": req.temperature,
            },
        )
        return EndpointChatResponse.model_validate(raw)

    async def reap_stale_endpoints(self, *, now: int | None = None) -> int:
        """Stop all warm/warming endpoints past idle_ttl or max_session_seconds."""
        stale = await self.storage.find_stale_endpoints(now=now)
        reaped = 0
        for ep in stale:
            await self.sleep(ep.id)
            reaped += 1
        return reaped

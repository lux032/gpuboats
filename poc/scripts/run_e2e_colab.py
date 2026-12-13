"""Gate 3 & Gate 4 E2E runner: Managed Runtime lifecycle and embedding template."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from colab_poc.colab_adapter import ColabAdapter
from colab_poc.credentials import CredentialVault
from colab_poc.store import JobStore, new_id
from colab_poc.templates import load_template

DATA_DIR = Path.home() / "colab-casa" / "poc_data"
POC_ROOT = Path(__file__).resolve().parent.parent
ACCOUNT_ID = "acc-primary"


async def main() -> int:
    run_gpu = "--gpu" in sys.argv
    vault = CredentialVault(
        vault_dir=DATA_DIR / "vault",
        master_key_path=DATA_DIR / "master.key",
    )
    swept = vault.cleanup_stale_run_dirs()
    print(f"[Startup] Swept stale tmpfs run dirs: {swept}")

    fixtures_dir = POC_ROOT / "fixtures"
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    log_dir = DATA_DIR / "logs"
    adapter = ColabAdapter(vault=vault, log_dir=log_dir, max_gpu_launches=1)
    store = JobStore(DATA_DIR / "poc_e2e.db", backend="aiosqlite")
    await store.open()

    try:
        await store.ensure_account(ACCOUNT_ID, "colab", "primary")

        print("\n=== 1. Capturing CLI fixtures (whoami / usage / sessions) ===")
        for name, coro in [
            ("whoami", adapter.whoami(ACCOUNT_ID)),
            ("usage", adapter.usage(ACCOUNT_ID)),
            ("sessions", adapter.sessions(ACCOUNT_ID)),
        ]:
            res = await coro
            (fixtures_dir / f"{name}.txt").write_text(
                f"RC={res.returncode}\n---STDOUT---\n{res.stdout}\n---STDERR---\n{res.stderr}\n",
                encoding="utf-8",
            )
            print(f"  colab {name}: rc={res.returncode}")
            if res.returncode != 0:
                print(res.stderr[:400])
                return 1

        print("\n=== 2. CPU Managed Runtime full lifecycle (gpu-smoke-test) ===")
        smoke_tpl = load_template(POC_ROOT / "templates" / "gpu-smoke-test")
        smoke_tpl.validate_params({"timeout_seconds": 180})
        smoke_tpl.check_budget("CPU", 180, max_cu_budget=1.0)

        job_id, _ = await store.submit_job(
            account_id=ACCOUNT_ID,
            idempotency_key=f"cpu-smoke-{new_id()[:8]}",
            payload={"template": "gpu-smoke-test", "accelerator": "CPU"},
            template_name="gpu-smoke-test",
            timeout_seconds=180,
            max_cu_budget=1.0,
        )
        claimed = await store.claim_next_job("e2e-worker")
        assert claimed is not None
        session_name = f"casa-{job_id[:8]}"

        rt_id = await store.write_ahead_runtime(
            account_id=ACCOUNT_ID,
            job_id=job_id,
            attempt_token=session_name,
            lease_epoch=claimed.lease_epoch,
            accelerator="CPU",
        )
        try:
            res_new = await adapter.new_session(ACCOUNT_ID, session_name, gpu=None, job_id=job_id)
            (fixtures_dir / "new_cpu.txt").write_text(
                f"RC={res_new.returncode}\n{res_new.stdout}\n{res_new.stderr}\n", encoding="utf-8"
            )
            assert res_new.returncode == 0, f"new_session failed: {res_new.stderr}"
            await store.bind_provider_runtime_id(rt_id, session_name)
            await store.update_status(job_id, status="running", lease_epoch=claimed.lease_epoch)

            res_exec = await adapter.exec_file(
                ACCOUNT_ID,
                session_name,
                smoke_tpl.script_path,
                env_vars={"CASA_TIMEOUT_SECONDS": "180"},
                job_id=job_id,
            )
            assert res_exec.returncode == 0, f"exec failed: {res_exec.stderr}"

            out_file = DATA_DIR / "artifacts" / job_id / "smoke_result.json"
            res_dl = await adapter.download(
                ACCOUNT_ID, session_name, "/content/smoke_result.json", out_file, job_id=job_id
            )
            assert res_dl.returncode == 0, f"download failed: {res_dl.stderr}"
            print("  [CPU Smoke Result]", out_file.read_text(encoding="utf-8").strip())
        finally:
            res_stop = await adapter.stop_session(ACCOUNT_ID, session_name, job_id=job_id)
            print(f"  colab stop {session_name}: rc={res_stop.returncode}")

        await store.update_status(
            job_id,
            status="succeeded",
            lease_epoch=claimed.lease_epoch,
            runtime_cleanup_state="released",
        )

        if run_gpu:
            print("\n=== 3. Controlled 1x T4 GPU embedding-batch template E2E ===")
            emb_tpl = load_template(POC_ROOT / "templates" / "embedding-batch")
            params = {
                "model_name": "BAAI/bge-small-zh-v1.5",
                "batch_size": 8,
                "normalize": True,
                "timeout_seconds": 600,
            }
            emb_tpl.validate_params(params)
            est = emb_tpl.check_budget("T4", 600, max_cu_budget=2.0)
            print(f"  Budget check passed: estimated={est} CU <= 2.0 CU")

            sample_in = DATA_DIR / "sample_input.jsonl"
            samples = [
                {"id": f"doc-{i}", "text": f"Colab.casa 自托管 GPU 算力平台测试文本 #{i}"}
                for i in range(10)
            ]
            sample_in.write_text(
                "\n".join(json.dumps(s, ensure_ascii=False) for s in samples) + "\n",
                encoding="utf-8",
            )

            gpu_job_id, _ = await store.submit_job(
                account_id=ACCOUNT_ID,
                idempotency_key=f"gpu-emb-{new_id()[:8]}",
                payload=params,
                template_name="embedding-batch",
                timeout_seconds=600,
                max_cu_budget=2.0,
            )
            gpu_claimed = await store.claim_next_job("e2e-worker")
            assert gpu_claimed is not None
            gpu_session = f"casa-{gpu_job_id[:8]}"
            gpu_rt_id = await store.write_ahead_runtime(
                account_id=ACCOUNT_ID,
                job_id=gpu_job_id,
                attempt_token=gpu_session,
                lease_epoch=gpu_claimed.lease_epoch,
                accelerator="T4",
            )
            try:
                r_new = await adapter.new_session(
                    ACCOUNT_ID, gpu_session, gpu="T4", job_id=gpu_job_id
                )
                assert r_new.returncode == 0, f"T4 new failed: {r_new.stderr}"
                await store.bind_provider_runtime_id(gpu_rt_id, gpu_session)

                r_up = await adapter.upload(
                    ACCOUNT_ID, gpu_session, sample_in, "/content/input.jsonl", job_id=gpu_job_id
                )
                assert r_up.returncode == 0, f"upload failed: {r_up.stderr}"

                r_ex = await adapter.exec_file(
                    ACCOUNT_ID,
                    gpu_session,
                    emb_tpl.script_path,
                    env_vars={
                        "CASA_MODEL_NAME": str(params["model_name"]),
                        "CASA_BATCH_SIZE": str(params["batch_size"]),
                        "CASA_NORMALIZE": "true",
                        "CASA_TIMEOUT_SECONDS": "600",
                    },
                    job_id=gpu_job_id,
                )
                assert r_ex.returncode == 0, f"exec failed: {r_ex.stderr}"

                art_dir = DATA_DIR / "artifacts" / gpu_job_id
                r_m = await adapter.download(
                    ACCOUNT_ID,
                    gpu_session,
                    "/content/manifest.json",
                    art_dir / "manifest.json",
                    job_id=gpu_job_id,
                )
                r_e = await adapter.download(
                    ACCOUNT_ID,
                    gpu_session,
                    "/content/embeddings.jsonl",
                    art_dir / "embeddings.jsonl",
                    job_id=gpu_job_id,
                )
                assert r_m.returncode == 0 and r_e.returncode == 0
                manifest = json.loads((art_dir / "manifest.json").read_text(encoding="utf-8"))
                emb_lines = (art_dir / "embeddings.jsonl").read_text(encoding="utf-8").splitlines()
                assert len(emb_lines) == 10
                print("  [GPU Embedding Manifest]", json.dumps(manifest, ensure_ascii=False))
            finally:
                r_stop = await adapter.stop_session(ACCOUNT_ID, gpu_session, job_id=gpu_job_id)
                print(f"  colab stop {gpu_session}: rc={r_stop.returncode}")

            await store.update_status(
                gpu_job_id,
                status="succeeded",
                lease_epoch=gpu_claimed.lease_epoch,
                runtime_cleanup_state="released",
            )

        print("\n=== 4. Zero-leak security verification ===")
        leftovers = list(vault.run_root.iterdir()) if vault.run_root.exists() else []
        assert leftovers == [], f"Leftover tmpfs dirs found: {leftovers}"
        for log_file in log_dir.glob("*.log"):
            txt = log_file.read_text(encoding="utf-8", errors="replace")
            assert "ya29." not in txt and "1//" not in txt, f"Token leak in {log_file}"
        print("  [OK] Zero plaintext token residue in /dev/shm and logs.")
        return 0
    finally:
        await store.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

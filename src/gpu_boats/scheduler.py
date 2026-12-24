"""Single-table async scheduler, fenced heartbeat, bounded cancel, and orphan reconciler."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import math
import secrets
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from gpu_boats.config import Settings
from gpu_boats.endpoints import ENDPOINT_TOKEN_VAULT_NAMESPACE, EndpointManager
from gpu_boats.estimator import get_cu_rate_per_hour
from gpu_boats.models import (
    AccountStatus,
    CleanupState,
    JobRecord,
    JobStatus,
    RuntimeState,
)
from gpu_boats.object_store import ArtifactObjectStore, LocalArtifactStore
from gpu_boats.providers.base import (
    ComputeProvider,
    CreateRolledBackError,
    PreCreateValidationError,
    ProviderAbuseGuardError,
    ProviderRateLimitError,
)
from gpu_boats.providers.registry import ProviderRegistry
from gpu_boats.security import CredentialVault, LogSanitizer, safe_resolve_under
from gpu_boats.storage import LeaseLostError, Storage, now_ms
from gpu_boats.webhooks import WebhookDispatcher

logger = logging.getLogger(__name__)
JOB_ENV_VAULT_NAMESPACE = "job_env"


class Scheduler:
    """Single-writer async scheduler and reconciler."""

    def __init__(
        self,
        settings: Settings,
        storage: Storage,
        provider: ComputeProvider | ProviderRegistry,
        *,
        artifact_store: ArtifactObjectStore | None = None,
        webhooks: WebhookDispatcher | None = None,
        endpoints: EndpointManager | None = None,
        vault: CredentialVault | None = None,
        absence_verify_attempts: int = 3,
        absence_verify_delay: float = 0.25,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.webhooks = webhooks
        self.endpoints = endpoints
        self.vault = vault
        self._absence_verify_attempts = max(1, absence_verify_attempts)
        self._absence_verify_delay = max(0.0, absence_verify_delay)
        if isinstance(provider, ProviderRegistry):
            self.providers = provider
        else:
            reg = ProviderRegistry({provider.capabilities().name: provider})
            if not reg.has("colab"):
                reg.register("colab", provider)
            self.providers = reg
        self.artifact_store: ArtifactObjectStore = (
            artifact_store or LocalArtifactStore(settings.artifact_dir)
        )
        self._stop_event = asyncio.Event()
        self._cancel_events: dict[str, asyncio.Event] = {}
        self._worker_task: asyncio.Task[None] | None = None
        self._reconcile_task: asyncio.Task[None] | None = None
        self._usage_task: asyncio.Task[None] | None = None
        self._last_auth_prune_monotonic: float = 0.0
        self._in_flight_vault_refs_provider: Callable[[], set[str]] | None = None

    def set_in_flight_vault_refs_provider(self, provider: Callable[[], set[str]]) -> None:
        self._in_flight_vault_refs_provider = provider

    async def _provider_for_account(self, account_id: str) -> ComputeProvider:
        acc = await self.storage.get_account(account_id)
        if acc is None:
            raise RuntimeError(f"Account '{account_id}' not found during provider resolution")
        if not self.providers.has(acc.provider):
            raise RuntimeError(
                f"Compute provider '{acc.provider}' for account '{account_id}' is not registered"
            )
        return self.providers.get(acc.provider)

    def notify_cancel(self, job_id: str) -> None:
        ev = self._cancel_events.get(job_id)
        if ev is not None:
            ev.set()

    async def start(self) -> None:
        await self.reconcile_once(startup=True)
        self._stop_event.clear()
        self._worker_task = asyncio.create_task(self._worker_loop(), name="boats-worker")
        self._reconcile_task = asyncio.create_task(
            self._reconcile_loop(), name="boats-reconciler"
        )
        self._usage_task = asyncio.create_task(
            self._usage_sync_loop(), name="boats-usage-syncer"
        )

    async def stop(self, *, timeout_seconds: float = 15.0) -> None:
        self._stop_event.set()
        tasks = [
            t for t in (self._worker_task, self._reconcile_task, self._usage_task) if t is not None
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(
                    asyncio.gather(*tasks, return_exceptions=True),
                    timeout=max(1.0, timeout_seconds),
                )

    async def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                ran = await self.process_one_job()
                if not ran:
                    await asyncio.sleep(self.settings.poll_interval_seconds)
            except asyncio.CancelledError:
                raise
            except Exception:
                await asyncio.sleep(self.settings.poll_interval_seconds)

    async def _reconcile_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.sleep(self.settings.reconcile_interval_seconds)
                await self.reconcile_once()
                now_mono = time.monotonic()
                if now_mono - self._last_auth_prune_monotonic >= 300.0:
                    await self.storage.prune_auth_tables()
                    # Atomic 'deleting' claim eliminates check-vs-delete race (R-07 P1-B).
                    candidates = await self.storage.claim_expired_unreferenced_staged_uploads()
                    deleted_ids: list[str] = []
                    for uid, rel_path in candidates:
                        try:
                            await self.artifact_store.delete(rel_path)
                            deleted_ids.append(uid)
                        except Exception:
                            logger.debug("Deferred pruning expired staged upload %s", rel_path)
                    if deleted_ids:
                        await self.storage.delete_staged_uploads_by_ids(deleted_ids)
                    await self._sweep_orphan_env_vault_refs()
                    await self._sweep_orphan_endpoint_token_vault_refs()
                    await self._sweep_provider_staging_dirs()
                    self._last_auth_prune_monotonic = now_mono
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Reconciler iteration failed")

    async def _usage_sync_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.sleep(self.settings.usage_sync_interval_seconds)
                for acc in await self.storage.list_accounts():
                    if acc.status != AccountStatus.ACTIVE:
                        continue
                    try:
                        prov = await self._provider_for_account(acc.id)
                        if not prov.capabilities().supports_usage_query:
                            continue
                        usage = await prov.get_usage(acc.id)
                        await self.storage.record_usage_snapshot(
                            account_id=acc.id,
                            cu_balance=usage.cu_balance,
                            usage_rate_per_hr=usage.usage_rate_per_hr,
                            active_assignments=usage.active_assignments,
                            billing_unit=usage.billing_unit,
                            voucher_balance=usage.voucher_balance,
                        )
                    except Exception:
                        logger.warning("Usage sync failed for account %s", acc.id)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Usage sync loop failed")

    def _current_provider_mode(self) -> str:
        return "mock" if self.settings.provider_mode == "mock" else "live"

    async def process_one_job(self) -> bool:
        """Claim and execute at most one queued job. Returns True if a job was claimed."""
        job = await self.storage.claim_next_job(
            self.settings.worker_id,
            lease_ttl_ms=self.settings.lease_ttl_ms,
            allow_gpu=not self.settings.gpu_kill_switch,
            provider_mode=self._current_provider_mode(),
        )
        if job is None:
            return False
        await self._execute_claimed_job(job)
        return True

    async def _execute_claimed_job(self, job: JobRecord) -> None:
        cancel_ev = asyncio.Event()
        self._cancel_events[job.id] = cancel_ev
        lease_lost = asyncio.Event()
        hb_stop = asyncio.Event()

        async def _heartbeat_loop() -> None:
            # Keep renewing lease even after user cancel until cleanup & finalization complete
            while not hb_stop.is_set() and not lease_lost.is_set():
                await asyncio.sleep(self.settings.heartbeat_interval_seconds)
                if hb_stop.is_set():
                    return
                try:
                    ok = await self.storage.heartbeat(
                        job.id,
                        self.settings.worker_id,
                        job.lease_epoch,
                        self.settings.lease_ttl_ms,
                    )
                    if not ok:
                        lease_lost.set()
                        cancel_ev.set()
                        return
                    cur = await self.storage.get_job(job.id)
                    if cur is not None and cur.status == JobStatus.CANCEL_REQUESTED:
                        cancel_ev.set()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning(
                        "Transient heartbeat error for job %s (%s); will retry",
                        job.id,
                        type(exc).__name__,
                    )

        hb_task = asyncio.create_task(_heartbeat_loop())
        attempt_token = f"boats-{secrets.token_hex(8)}"
        accelerator = str(job.payload.get("accelerator", "CPU"))
        script_content = str(job.payload.get("script_content", ""))
        env_vault_ref = job.payload.get("env_vault_ref")
        env_vars = {str(k): str(v) for k, v in dict(job.payload.get("env_vars", {})).items()}

        rt_id: str | None = None
        endpoint_id: str | None = None
        final_status = JobStatus.FAILED
        error_code: str | None = None
        error_message: str | None = None
        requeued_for_kill_switch = False
        create_confirmed_clean = False
        create_never_dispatched = False

        try:
            # Decrypt job env_vars INSIDE lifecycle try/finally so errors cleanly stop heartbeat,
            # pop _cancel_events, delete vault ref, handle cancel race, and emit webhook (N-07).
            if isinstance(env_vault_ref, str) and env_vault_ref:
                if self.vault is None:
                    error_code = "JOB_ENV_VAULT_ERROR"
                    error_message = "Credential vault unavailable for encrypted job env_vars"
                    return
                try:
                    loaded_env = self.vault.load_account_secret_json(
                        env_vault_ref, JOB_ENV_VAULT_NAMESPACE
                    )
                    env_vars.update({str(k): str(v) for k, v in loaded_env.items()})
                except Exception as exc:
                    logger.warning("Failed to decrypt job env vault ref for %s: %s", job.id, exc)
                    error_code = "JOB_ENV_VAULT_ERROR"
                    error_message = "Encrypted job environment variables could not be decrypted"
                    return

            # Double-check global GPU kill switch right before provisioning any remote GPU (P1-04)
            if self.settings.gpu_kill_switch and accelerator != "CPU":
                requeued_for_kill_switch = await self.storage.requeue_job_for_kill_switch(
                    job.id,
                    worker_id=self.settings.worker_id,
                    lease_epoch=job.lease_epoch,
                )
                return

            prov = await self._provider_for_account(job.account_id)
            acc_rec = await self.storage.get_account(job.account_id)
            if (
                acc_rec is not None
                and acc_rec.provider == "colab"
                and not getattr(prov, "has_assign_gate", False)
            ):
                eff_spacing_s = (
                    0
                    if (
                        prov.capabilities().name == "mock"
                        or self._current_provider_mode() == "mock"
                    )
                    else self.settings.colab_assign_min_spacing_seconds
                )
                rl_status, c1h, c24h, next_avail_ms = (
                    await self.storage.atomic_try_record_assign_attempt(
                        job.account_id,
                        endpoint_id=None,
                        accelerator=accelerator,
                        limit_1h=self.settings.colab_assign_limit_1h,
                        limit_24h=self.settings.colab_assign_limit_24h,
                        min_spacing_seconds=eff_spacing_s,
                    )
                )
                if rl_status == "min_spacing" and next_avail_ms is not None:
                    wait_sp = max(0.0, (next_avail_ms - now_ms()) / 1000.0)
                    if wait_sp > 0:
                        try:
                            await asyncio.wait_for(cancel_ev.wait(), timeout=wait_sp)
                            final_status = JobStatus.CANCELLED
                            return
                        except TimeoutError:
                            pass
                    if cancel_ev.is_set():
                        final_status = JobStatus.CANCELLED
                        return
                    rl_status, c1h, c24h, next_avail_ms = (
                        await self.storage.atomic_try_record_assign_attempt(
                            job.account_id,
                            endpoint_id=None,
                            accelerator=accelerator,
                            limit_1h=self.settings.colab_assign_limit_1h,
                            limit_24h=self.settings.colab_assign_limit_24h,
                            min_spacing_seconds=eff_spacing_s,
                        )
                    )
                if rl_status != "allowed":
                    retry_s = (
                        max(1, math.ceil((next_avail_ms - now_ms()) / 1000.0))
                        if next_avail_ms is not None
                        else 60
                    )
                    next_iso = (
                        datetime.fromtimestamp(next_avail_ms / 1000.0, tz=UTC).strftime(
                            "%H:%M:%S UTC"
                        )
                        if next_avail_ms is not None
                        else "soon"
                    )
                    raise ProviderRateLimitError(
                        f"Colab anti-abuse assign rate limit reached for account "
                        f"'{job.account_id}' ({c1h}/{self.settings.colab_assign_limit_1h} in 1h, "
                        f"{c24h}/{self.settings.colab_assign_limit_24h} in 24h; "
                        f"next available at {next_iso})",
                        account_id=job.account_id,
                        reason=rl_status,
                        count_1h=c1h,
                        limit_1h=self.settings.colab_assign_limit_1h,
                        count_24h=c24h,
                        limit_24h=self.settings.colab_assign_limit_24h,
                        next_available_at_ms=next_avail_ms,
                        retry_after_seconds=retry_s,
                    )
            rt = await self.storage.write_ahead_runtime(
                account_id=job.account_id,
                job_id=job.id,
                attempt_token=attempt_token,
                worker_id=self.settings.worker_id,
                lease_epoch=job.lease_epoch,
                accelerator=accelerator,
                provider_mode=self._current_provider_mode(),
            )
            rt_id = rt.id
            await self.storage.append_event(
                job.id, "runtime_creating", {"attempt_token": attempt_token}
            )

            endpoint_id = await prov.create_runtime(
                job.account_id,
                attempt_token,
                accelerator,
                job_id=job.id,
                cancel_event=cancel_ev,
            )
            try:
                await self.storage.bind_provider_runtime_id(
                    rt_id,
                    endpoint_id,
                    worker_id=self.settings.worker_id,
                    lease_epoch=job.lease_epoch,
                )
            except LeaseLostError:
                # Durably record late-returned provider_runtime_id WITHOUT activating runtime so
                # even if subsequent stop/crash fails, reconciler knows exact remote ID (R-06 P1-B).
                if rt_id is not None and endpoint_id is not None:
                    with contextlib.suppress(Exception):
                        await self.storage.record_late_provider_runtime_id(rt_id, endpoint_id)
                # Distinguish cooperative stop/cancel while create_runtime() was in flight
                # (worker STILL holds lease) from genuine lease expiration (R-06).
                cur_j = await self.storage.get_job(job.id)
                if (
                    cur_j is not None
                    and cur_j.lease_owner == self.settings.worker_id
                    and cur_j.lease_epoch == job.lease_epoch
                    and cur_j.status in (JobStatus.CANCEL_REQUESTED, JobStatus.CANCELLED)
                ):
                    cancel_ev.set()
                    final_status = JobStatus.CANCELLED
                    return
                if endpoint_id is not None:
                    try:
                        await prov.stop_runtime(job.account_id, endpoint_id, job_id=job.id)
                    except Exception:
                        logger.warning(
                            "Best-effort stop after lease loss failed for %s (%s)",
                            job.id,
                            endpoint_id,
                        )
                raise
            await self.storage.append_event(
                job.id, "runtime_ready", {"endpoint_id": endpoint_id}
            )

            if cancel_ev.is_set():
                final_status = JobStatus.CANCELLED
                return

            input_artifacts = list(job.payload.get("input_artifacts", []))
            expected_outputs = list(job.payload.get("expected_outputs", []))

            current_stage = JobStatus.PROVISIONING
            if input_artifacts:
                moved_up = await self.storage.fenced_transition(
                    job.id,
                    worker_id=self.settings.worker_id,
                    lease_epoch=job.lease_epoch,
                    expected_statuses=(JobStatus.PROVISIONING,),
                    new_status=JobStatus.UPLOADING,
                )
                if not moved_up:
                    cur_job = await self.storage.get_job(job.id)
                    if cur_job is not None and cur_job.status == JobStatus.CANCEL_REQUESTED:
                        cancel_ev.set()
                        final_status = JobStatus.CANCELLED
                        return
                    lease_lost.set()
                    return
                current_stage = JobStatus.UPLOADING
                for item in input_artifacts:
                    rel_path = str(item["rel_path"])
                    staged_tmp: Path | None = None
                    if self.settings.artifact_backend == "local":
                        local_file = safe_resolve_under(self.settings.artifact_dir, rel_path)
                    else:
                        raw_bytes = await self.artifact_store.get_bytes(
                            rel_path, max_bytes=self.settings.max_artifact_bytes
                        )
                        stage_dir = safe_resolve_under(
                            self.settings.artifact_dir, f"{job.id}/_staging"
                        )
                        stage_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
                        stage_name = f"{secrets.token_hex(8)}_{item.get('filename', 'in')}"
                        staged_tmp = stage_dir / stage_name
                        await asyncio.to_thread(staged_tmp.write_bytes, raw_bytes)
                        local_file = staged_tmp
                    try:
                        expected_sha = item.get("sha256")
                        if expected_sha is not None:
                            actual_sha, _ = await asyncio.to_thread(
                                self._stream_sha256_and_size, local_file
                            )
                            if actual_sha != expected_sha:
                                final_status = JobStatus.FAILED
                                error_code = "ARTIFACT_INTEGRITY_ERROR"
                                error_message = f"SHA256 mismatch for input {item.get('filename')}"
                                return
                        up_res = await prov.upload(
                            job.account_id,
                            attempt_token,
                            local_file,
                            str(item["remote_path"]),
                            job_id=job.id,
                        )
                        if up_res.returncode != 0:
                            final_status = JobStatus.FAILED
                            error_code = "UPLOAD_FAILED"
                            error_message = (up_res.stderr or "Input upload failed")[:500]
                            return
                    finally:
                        if staged_tmp is not None:
                            staged_tmp.unlink(missing_ok=True)

            moved = await self.storage.fenced_transition(
                job.id,
                worker_id=self.settings.worker_id,
                lease_epoch=job.lease_epoch,
                expected_statuses=(current_stage,),
                new_status=JobStatus.RUNNING,
            )
            if not moved:
                cur_job = await self.storage.get_job(job.id)
                if cur_job is not None and cur_job.status == JobStatus.CANCEL_REQUESTED:
                    cancel_ev.set()
                    final_status = JobStatus.CANCELLED
                    return
                lease_lost.set()
                return

            job_work_dir = safe_resolve_under(self.settings.artifact_dir, job.id)
            job_work_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            script_path = job_work_dir / "job_script.py"
            script_path.write_text(script_content, encoding="utf-8")

            res = await prov.execute_script(
                job.account_id,
                attempt_token,
                script_path,
                job_id=job.id,
                env_vars=env_vars,
                timeout_seconds=job.timeout_seconds,
                cancel_event=cancel_ev,
            )
            if res.cancelled or cancel_ev.is_set():
                final_status = JobStatus.CANCELLED
            elif res.timed_out:
                final_status = JobStatus.FAILED
                error_code = "JOB_TIMEOUT"
                error_message = f"Job exceeded timeout of {job.timeout_seconds}s"
            elif res.returncode != 0:
                final_status = JobStatus.FAILED
                error_code = "REMOTE_EXEC_FAILED"
                error_message = (res.stderr or f"exit_code={res.returncode}")[:500]
            else:
                if expected_outputs:
                    moved_dl = await self.storage.fenced_transition(
                        job.id,
                        worker_id=self.settings.worker_id,
                        lease_epoch=job.lease_epoch,
                        expected_statuses=(JobStatus.RUNNING,),
                        new_status=JobStatus.DOWNLOADING,
                    )
                    if not moved_dl:
                        cur_job = await self.storage.get_job(job.id)
                        if cur_job is not None and cur_job.status == JobStatus.CANCEL_REQUESTED:
                            cancel_ev.set()
                            final_status = JobStatus.CANCELLED
                            return
                        lease_lost.set()
                        return
                    for out_item in expected_outputs:
                        fname = str(out_item["filename"])
                        rpath = str(out_item["remote_path"])
                        rel = f"{job.id}/outputs/{fname}"
                        local_out = safe_resolve_under(self.settings.artifact_dir, rel)
                        dl_res = await prov.download(
                            job.account_id,
                            attempt_token,
                            rpath,
                            local_out,
                            job_id=job.id,
                            max_bytes=self.settings.max_artifact_bytes,
                        )
                        if dl_res.returncode != 0 or not local_out.exists():
                            final_status = JobStatus.FAILED
                            if "ARTIFACT_TOO_LARGE" in (dl_res.stderr or ""):
                                error_code = "ARTIFACT_TOO_LARGE"
                                error_message = f"Output artifact {fname} exceeds max size limit"
                            else:
                                error_code = "DOWNLOAD_FAILED"
                                error_message = (
                                    dl_res.stderr or f"Failed to download {rpath}"
                                )[:500]
                            return
                        size_bytes = await asyncio.to_thread(lambda p=local_out: p.stat().st_size)
                        if size_bytes > self.settings.max_artifact_bytes:
                            local_out.unlink(missing_ok=True)
                            final_status = JobStatus.FAILED
                            error_code = "ARTIFACT_TOO_LARGE"
                            error_message = f"Output artifact {fname} exceeds max size limit"
                            return
                        digest, size_bytes = await asyncio.to_thread(
                            self._stream_sha256_and_size, local_out
                        )
                        if self.settings.artifact_backend == "s3":
                            out_bytes = await asyncio.to_thread(local_out.read_bytes)
                            size_bytes, digest = await self.artifact_store.put_bytes(rel, out_bytes)
                            local_out.unlink(missing_ok=True)
                        await self.storage.create_artifact(
                            job_id=job.id,
                            direction="output",
                            filename=fname,
                            rel_path=rel,
                            size_bytes=size_bytes,
                            sha256=digest,
                            owner_user_id=job.owner_user_id,
                        )
                final_status = JobStatus.SUCCEEDED
        except asyncio.CancelledError:
            # Graceful Control Plane shutdown: mark INTERRUPTED with explicit error_code
            # instead of falling through as unexplained FAILED (P2-B).
            final_status = JobStatus.INTERRUPTED
            error_code = "SHUTDOWN_INTERRUPTED"
            error_message = "Job interrupted by Control Plane shutdown"
            raise
        except LeaseLostError:
            lease_lost.set()
        except PreCreateValidationError as exc:
            # Local config/credential check failed BEFORE any remote create call was sent:
            # zero remote GPU exists; mark runtime stopped without freezing account (P1-03).
            create_confirmed_clean = True
            create_never_dispatched = True
            final_status = JobStatus.FAILED
            error_code = "PRE_CREATE_VALIDATION_ERROR"
            error_message = str(exc)[:500]
        except ProviderRateLimitError as exc:
            create_confirmed_clean = True
            create_never_dispatched = True
            final_status = JobStatus.FAILED
            error_code = "HUNT_RATE_LIMITED"
            error_message = str(exc)[:500]
        except ProviderAbuseGuardError as exc:
            create_confirmed_clean = bool(exc.confirmed_no_runtime)
            create_never_dispatched = False
            final_status = JobStatus.FAILED
            error_code = "ANTI_ABUSE_GUARD"
            error_message = str(exc)[:500]
        except CreateRolledBackError as exc:
            # Post-create failure where provider explicitly confirmed remote termination &
            # absence: safe to mark runtime stopped without permanent freeze (P1-03).
            create_confirmed_clean = True
            final_status = JobStatus.CANCELLED if cancel_ev.is_set() else JobStatus.FAILED
            error_code = None if cancel_ev.is_set() else "CREATE_ROLLED_BACK"
            error_message = None if cancel_ev.is_set() else str(exc)[:500]
        except Exception as exc:
            if cancel_ev.is_set():
                final_status = JobStatus.CANCELLED
            else:
                final_status = JobStatus.FAILED
                error_code = "EXECUTION_ERROR"
                error_message = str(exc)[:500]
        finally:
            try:
                if not lease_lost.is_set() and not requeued_for_kill_switch:
                    if rt_id is None and endpoint_id is None:
                        # Failed before write_ahead_runtime / create_runtime was ever attempted:
                        # no remote GPU was allocated, so do not freeze the account (N-07 / G-09).
                        cleanup_state = CleanupState.NONE
                    elif create_confirmed_clean:
                        cleanup_state = CleanupState.RELEASED
                        if rt_id is not None:
                            pre_cu = (
                                0.0
                                if create_never_dispatched
                                else self._compute_elapsed_cu(
                                    accelerator=accelerator,
                                    start_ts=job.started_at or job.created_at,
                                    estimated_cu=job.estimated_cu,
                                    cleanup_state=CleanupState.RELEASED,
                                )
                            )
                            await self.storage.atomic_confirm_runtime_released(
                                rt_id, actual_cu=pre_cu
                            )
                    else:
                        # Keep heartbeat alive during cleanup under exclusive release ownership
                        worker_rel_owner = f"worker:{self.settings.worker_id}:{job.lease_epoch}"
                        est_release_cu = self._compute_elapsed_cu(
                            accelerator=accelerator,
                            start_ts=job.started_at or job.created_at,
                            estimated_cu=job.estimated_cu,
                            cleanup_state=CleanupState.RELEASED,
                        )
                        cleanup_state = await self._bounded_cleanup(
                            account_id=job.account_id,
                            job_id=job.id,
                            rt_id=rt_id,
                            attempt_token=attempt_token,
                            endpoint_id=endpoint_id,
                            release_owner=worker_rel_owner,
                            settle_job_actual_cu=est_release_cu,
                        )
                    cur_after = await self.storage.get_job(job.id)
                    if cur_after is not None and cur_after.status == JobStatus.CANCEL_REQUESTED:
                        final_status = JobStatus.CANCELLED

                    if (
                        (rt_id is not None or endpoint_id is not None)
                        and cleanup_state != CleanupState.RELEASED
                    ):
                        await self.storage.update_account_status(
                            job.account_id,
                            status=AccountStatus.FROZEN,
                            frozen_provider_mode=self._current_provider_mode(),
                        )
                        await self.storage.append_event(
                            job.id,
                            "account_frozen_cleanup_unknown",
                            {"attempt_token": attempt_token, "endpoint_id": endpoint_id},
                        )
                        final_status = (
                            JobStatus.INTERRUPTED
                            if final_status == JobStatus.CANCELLED
                            else JobStatus.FAILED
                        )
                        error_code = error_code or "CLEANUP_UNCONFIRMED"
                        error_message = (
                            error_message or "Remote runtime release unconfirmed; account frozen"
                        )

                    # Compute UNCAPPED actual consumed CU for started/allocated jobs (R-02).
                    # Pre-provisioning/pre-create validation failure bills 0.0.
                    actual_cu: float | None = None
                    if (rt_id is None and endpoint_id is None) or create_never_dispatched:
                        actual_cu = 0.0
                    elif rt_id is not None or job.started_at is not None:
                        actual_cu = self._compute_elapsed_cu(
                            accelerator=accelerator,
                            start_ts=job.started_at or job.created_at,
                            estimated_cu=job.estimated_cu,
                            cleanup_state=cleanup_state,
                        )

                    # Sanitize error_message against task env secrets before persisting (P2-14)
                    if error_message is not None:
                        env_secrets = [v for v in env_vars.values() if len(v) >= 6]
                        error_message = LogSanitizer(env_secrets).sanitize_line(error_message)[
                            :500
                        ]

                    transitioned = await self.storage.fenced_transition(
                        job.id,
                        worker_id=self.settings.worker_id,
                        lease_epoch=job.lease_epoch,
                        expected_statuses=(
                            JobStatus.PROVISIONING,
                            JobStatus.UPLOADING,
                            JobStatus.RUNNING,
                            JobStatus.DOWNLOADING,
                            JobStatus.STOPPING,
                            JobStatus.CANCEL_REQUESTED,
                        ),
                        new_status=final_status,
                        runtime_cleanup_state=cleanup_state,
                        error_code=error_code,
                        error_message=error_message,
                        actual_cu=actual_cu,
                    )
                    if (
                        transitioned
                        and self.webhooks is not None
                        and final_status
                        in {
                            JobStatus.SUCCEEDED,
                            JobStatus.FAILED,
                            JobStatus.CANCELLED,
                        }
                    ):
                        updated = await self.storage.get_job(job.id)
                        if updated is not None:
                            self.webhooks.dispatch_job_event(
                                updated, f"job.{final_status.value}"
                            )
            finally:
                hb_stop.set()
                hb_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await hb_task
                self._cancel_events.pop(job.id, None)
                if (
                    not requeued_for_kill_switch
                    and isinstance(env_vault_ref, str)
                    and env_vault_ref
                    and self.vault is not None
                ):
                    with contextlib.suppress(Exception):
                        self.vault.delete_account_secret_json(
                            env_vault_ref, JOB_ENV_VAULT_NAMESPACE
                        )

    @staticmethod
    def _stream_sha256_and_size(path: object) -> tuple[str, int]:
        from pathlib import Path

        h = hashlib.sha256()
        total = 0
        with Path(str(path)).open("rb") as f:
            while True:
                chunk = f.read(65_536)
                if not chunk:
                    break
                h.update(chunk)
                total += len(chunk)
        return h.hexdigest(), total

    async def _bounded_cleanup(
        self,
        *,
        account_id: str,
        job_id: str,
        rt_id: str | None,
        attempt_token: str,
        endpoint_id: str | None,
        release_owner: str | None = None,
        already_claimed: bool = False,
        settle_job_actual_cu: float | None = None,
    ) -> CleanupState:
        """Stop confirmed remote session (up to 3 retries) under single release ownership."""
        owns_claim = already_claimed
        resolved_prov: ComputeProvider | None = None

        async def _cleanup_local() -> None:
            nonlocal resolved_prov
            if resolved_prov is None:
                with contextlib.suppress(Exception):
                    resolved_prov = await self._provider_for_account(account_id)
            if resolved_prov is None:
                return
            cleanup_fn = getattr(resolved_prov, "cleanup_local_staging", None)
            if callable(cleanup_fn):
                with contextlib.suppress(Exception):
                    await cleanup_fn(account_id, endpoint_id or attempt_token)

        confirmed_released = False
        try:
            if rt_id is not None:
                rt_rec = await self.storage.get_runtime(rt_id)
                if rt_rec is not None and rt_rec.state == RuntimeState.STOPPED:
                    confirmed_released = True
                    return CleanupState.RELEASED
                if rt_rec is not None and rt_rec.provider_mode != self._current_provider_mode():
                    # Never confirm release across execution modes (e.g. live runtime in mock mode)
                    await self.storage.update_runtime_state(rt_id, RuntimeState.UNKNOWN)
                    return CleanupState.CLEANUP_UNKNOWN
                if release_owner is not None and not already_claimed:
                    c_status, _crt = await self.storage.claim_runtime_release(
                        rt_id, owner=release_owner
                    )
                    if c_status == "already_stopped":
                        confirmed_released = True
                        return CleanupState.RELEASED
                    if c_status != "claimed":
                        return CleanupState.CLEANUP_PENDING
                    owns_claim = True

            async def _mark_unknown_and_release() -> CleanupState:
                if rt_id is not None:
                    if release_owner is not None and owns_claim:
                        await self.storage.release_runtime_claim(
                            rt_id, owner=release_owner, new_state=RuntimeState.UNKNOWN
                        )
                    else:
                        await self.storage.update_runtime_state(rt_id, RuntimeState.UNKNOWN)
                return CleanupState.CLEANUP_UNKNOWN

            try:
                prov = await self._provider_for_account(account_id)
                resolved_prov = prov
            except Exception:
                return await _mark_unknown_and_release()

            caps = prov.capabilities()
            # When endpoint_id is KNOWN, NEVER skip stop_runtime on a single empty list_sessions
            # (R-03); directly execute stop_runtime and verify absence afterward.
            if endpoint_id is not None:
                stop_target = endpoint_id
            else:
                # Creation outcome unknown: search bounded rounds for a materialized session.
                # If never observed, fail closed (CLEANUP_UNKNOWN) rather than assuming absence
                # and erasing attempt_token (R-03).
                matched = []
                for idx in range(self._absence_verify_attempts):
                    try:
                        remote_sessions = await prov.list_sessions(account_id)
                    except Exception:
                        return await _mark_unknown_and_release()

                    matched = [s for s in remote_sessions if s.local_name == attempt_token]
                    if matched:
                        break
                    untracked = [s for s in remote_sessions if s.local_name is None]
                    if untracked or not caps.supports_named_sessions:
                        return await _mark_unknown_and_release()
                    if idx + 1 < self._absence_verify_attempts and self._absence_verify_delay > 0:
                        await asyncio.sleep(self._absence_verify_delay)

                if not matched:
                    return await _mark_unknown_and_release()
                stop_target = matched[0].endpoint_id

            for _ in range(3):
                if rt_id is not None:
                    cur_rt = await self.storage.get_runtime(rt_id)
                    if cur_rt is not None and cur_rt.state == RuntimeState.STOPPED:
                        confirmed_released = True
                        return CleanupState.RELEASED
                try:
                    res = await prov.stop_runtime(account_id, stop_target, job_id=job_id)
                except Exception:
                    res = None
                if res is not None and res.returncode == 0:
                    try:
                        after = await prov.list_sessions(account_id)
                    except Exception:
                        return await _mark_unknown_and_release()
                    still_there = any(
                        s.endpoint_id == stop_target or s.local_name == attempt_token
                        for s in after
                    )
                    if not still_there:
                        if rt_id is not None:
                            released_rt = await self.storage.atomic_confirm_runtime_released(
                                rt_id,
                                release_owner=release_owner if owns_claim else None,
                                actual_cu=settle_job_actual_cu,
                            )
                            if released_rt is None:
                                cur_rt = await self.storage.get_runtime(rt_id)
                                if cur_rt is not None and cur_rt.state == RuntimeState.STOPPED:
                                    confirmed_released = True
                                    return CleanupState.RELEASED
                                return CleanupState.CLEANUP_PENDING
                        confirmed_released = True
                        return CleanupState.RELEASED
                await asyncio.sleep(0.05)

            return await _mark_unknown_and_release()
        finally:
            if not confirmed_released and rt_id is not None and release_owner and owns_claim:
                with contextlib.suppress(Exception):
                    await self.storage.release_runtime_claim(rt_id, owner=release_owner)
            # Always clean up local plaintext staging (e.g. Kaggle) even on early returns/errors
            await _cleanup_local()

    @staticmethod
    def _compute_elapsed_cu(
        *,
        accelerator: str,
        start_ts: int,
        estimated_cu: float,
        cleanup_state: CleanupState,
    ) -> float:
        """Compute uncapped wall-clock CU; preserve at least estimated_cu while unconfirmed."""
        try:
            rate = get_cu_rate_per_hour(accelerator)
        except ValueError:
            rate = 0.0
        elapsed_s = max(1.0, (now_ms() - start_ts) / 1000.0)
        raw_spent = rate * (elapsed_s / 3600.0)
        min_spent = rate * (1.0 / 3600.0)
        spent = max(raw_spent, min_spent)
        if cleanup_state != CleanupState.RELEASED:
            spent = max(spent, estimated_cu)
        return round(spent, 6)

    def _delete_job_env_vault_ref(self, job: JobRecord) -> None:
        if self.vault is None:
            return
        env_ref = job.payload.get("env_vault_ref")
        if isinstance(env_ref, str) and env_ref:
            with contextlib.suppress(Exception):
                self.vault.delete_account_secret_json(env_ref, JOB_ENV_VAULT_NAMESPACE)

    async def _sweep_provider_staging_dirs(self) -> int:
        """Continuously retry failed local plaintext staging cleanup across providers (P1-07 C)."""
        total_cleaned = 0
        for name in self.providers.names():
            prov = self.providers.get(name)
            sweep_fn = getattr(prov, "sweep_stale_staging", None)
            if callable(sweep_fn):
                with contextlib.suppress(Exception):
                    res = await sweep_fn()
                    if isinstance(res, int):
                        total_cleaned += res
        return total_cleaned

    async def _sweep_orphan_env_vault_refs(self) -> int:
        """Remove orphan job_env vault files unreferenced by any active/in-flight job (P1-06)."""
        if self.vault is None:
            return 0
        in_flight_refs = (
            self._in_flight_vault_refs_provider()
            if self._in_flight_vault_refs_provider is not None
            else set()
        )
        active_refs = await self.storage.list_active_env_vault_refs() | in_flight_refs
        vault_dir = self.vault.vault_dir
        cutoff = time.time() - 300.0

        def _scan_and_delete() -> int:
            if not vault_dir.exists():
                return 0
            suffix = f".{JOB_ENV_VAULT_NAMESPACE}.enc"
            removed = 0
            for path in list(vault_dir.iterdir()):
                if not path.name.endswith(suffix):
                    continue
                ref_id = path.name[: -len(suffix)]
                if ref_id in active_refs:
                    continue
                try:
                    if path.stat().st_mtime > cutoff:
                        continue
                except OSError:
                    continue
                with contextlib.suppress(Exception):
                    assert self.vault is not None
                    self.vault.delete_account_secret_json(ref_id, JOB_ENV_VAULT_NAMESPACE)
                    removed += 1
            return removed

        return await asyncio.to_thread(_scan_and_delete)

    async def _sweep_orphan_endpoint_token_vault_refs(self) -> int:
        """Remove orphan endpoint_token vault files whose endpoint no longer exists or is asleep."""
        if self.vault is None:
            return 0
        endpoints = await self.storage.list_endpoints()
        active_ep_ids = {
            e.id for e in endpoints if e.state != "sleeping" or e.provider_runtime_id is not None
        }
        vault_dir = self.vault.vault_dir
        cutoff = time.time() - 300.0

        def _scan_and_delete() -> int:
            if not vault_dir.exists():
                return 0
            suffix = f".{ENDPOINT_TOKEN_VAULT_NAMESPACE}.enc"
            removed = 0
            for path in list(vault_dir.iterdir()):
                if not path.name.endswith(suffix):
                    continue
                ep_id = path.name[: -len(suffix)]
                if ep_id in active_ep_ids:
                    continue
                try:
                    if path.stat().st_mtime > cutoff:
                        continue
                except OSError:
                    continue
                with contextlib.suppress(Exception):
                    assert self.vault is not None
                    self.vault.delete_account_secret_json(ep_id, ENDPOINT_TOKEN_VAULT_NAMESPACE)
                    removed += 1
            return removed

        return await asyncio.to_thread(_scan_and_delete)

    async def _reconcile_unconfirmed_runtimes(self) -> list[str]:
        """Independently track & release UNKNOWN/STOPPING runtimes under single release ownership
        with atomic Runtime + Job + CU settlement (P1-02, R-03)."""
        current_mode = self._current_provider_mode()
        unconfirmed = await self.storage.find_unconfirmed_runtimes(provider_mode=current_mode)
        resolved_rt_ids: list[str] = []
        rec_owner = f"reconciler:{self.settings.worker_id}:{secrets.token_hex(4)}"
        for rt in unconfirmed:
            c_status, claimed_rt = await self.storage.claim_runtime_release(
                rt.id, owner=rec_owner
            )
            if c_status != "claimed" or claimed_rt is None:
                continue
            rt = claimed_rt
            released_cleanly = False
            try:
                try:
                    prov = await self._provider_for_account(rt.account_id)
                    remote_sessions = await prov.list_sessions(rt.account_id)
                except Exception as exc:
                    logger.debug(
                        "Deferred unconfirmed runtime check for %s: %s",
                        rt.id,
                        type(exc).__name__,
                    )
                    continue
                proven = [
                    s
                    for s in remote_sessions
                    if (rt.provider_runtime_id and s.endpoint_id == rt.provider_runtime_id)
                    or s.local_name == rt.attempt_token
                ]
                target_ep_id: str | None = None
                if proven:
                    target_ep_id = proven[0].endpoint_id
                    await self.storage.record_late_provider_runtime_id(rt.id, target_ep_id)
                elif rt.provider_runtime_id is not None:
                    target_ep_id = rt.provider_runtime_id
                else:
                    # Creation outcome unknown and not observed remotely: stay UNKNOWN fail-closed
                    continue

                settled_cu: float | None = None
                if rt.job_id is not None:
                    job = await self.storage.get_job(rt.job_id)
                    if job is not None:
                        settled_cu = self._compute_elapsed_cu(
                            accelerator=rt.accelerator,
                            start_ts=job.started_at or job.created_at,
                            estimated_cu=job.estimated_cu,
                            cleanup_state=CleanupState.RELEASED,
                        )
                cleanup_state = await self._bounded_cleanup(
                    account_id=rt.account_id,
                    job_id=rt.job_id or rt.id,
                    rt_id=rt.id,
                    attempt_token=rt.attempt_token,
                    endpoint_id=target_ep_id,
                    release_owner=rec_owner,
                    already_claimed=True,
                    settle_job_actual_cu=settled_cu,
                )
                if cleanup_state == CleanupState.RELEASED:
                    released_cleanly = True
                    resolved_rt_ids.append(rt.id)
            finally:
                if not released_cleanly:
                    with contextlib.suppress(Exception):
                        await self.storage.release_runtime_claim(rt.id, owner=rec_owner)
        return resolved_rt_ids

    async def reconcile_once(self, *, startup: bool = False) -> list[str]:
        """Atomically CAS expired leases & reconcile unconfirmed runtimes in current mode."""
        reconciled_ids: list[str] = []
        if self.endpoints is not None:
            await self.endpoints.reap_stale_endpoints(include_warming=startup)
        reconciler_id = f"reconciler-{self.settings.worker_id}"
        current_mode = self._current_provider_mode()
        # Filter expired in-flight jobs strictly by current provider_mode (R-05 P1-B)
        expired = await self.storage.find_expired_in_flight_jobs(provider_mode=current_mode)
        for job in expired:
            new_epoch = await self.storage.claim_expired_job_for_reconcile(
                job.id,
                expected_epoch=job.lease_epoch,
                reconciler_id=reconciler_id,
                lease_ttl_ms=self.settings.lease_ttl_ms,
            )
            if new_epoch is None:
                continue

            job_accel = str(job.payload.get("accelerator", "CPU"))
            rt = await self.storage.get_runtime(job.runtime_id) if job.runtime_id else None
            if rt is None:
                self._delete_job_env_vault_ref(job)
                await self.storage.mark_job_reconciled(
                    job.id,
                    reconciler_id=reconciler_id,
                    expected_epoch=new_epoch,
                    status=JobStatus.INTERRUPTED,
                    cleanup_state=CleanupState.RELEASED,
                    error_code="LEASE_EXPIRED_NO_RUNTIME",
                    error_message="Worker lease expired before runtime creation",
                    actual_cu=0.0,
                )
                reconciled_ids.append(job.id)
                continue

            if rt.provider_mode != current_mode:
                await self.storage.update_runtime_state(rt.id, RuntimeState.UNKNOWN)
                await self.storage.update_account_status(
                    job.account_id,
                    status=AccountStatus.FROZEN,
                    frozen_provider_mode=rt.provider_mode,
                )
                self._delete_job_env_vault_ref(job)
                await self.storage.mark_job_reconciled(
                    job.id,
                    reconciler_id=reconciler_id,
                    expected_epoch=new_epoch,
                    status=JobStatus.INTERRUPTED,
                    cleanup_state=CleanupState.CLEANUP_UNKNOWN,
                    error_code="CROSS_MODE_RECONCILE_BLOCKED",
                    error_message=(
                        f"Refusing to verify '{rt.provider_mode}' runtime while running "
                        f"in '{current_mode}' mode; account frozen"
                    ),
                    actual_cu=self._compute_elapsed_cu(
                        accelerator=job_accel,
                        start_ts=job.started_at or job.created_at,
                        estimated_cu=job.estimated_cu,
                        cleanup_state=CleanupState.CLEANUP_UNKNOWN,
                    ),
                )
                reconciled_ids.append(job.id)
                continue

            try:
                prov = await self._provider_for_account(job.account_id)
                remote_sessions = await prov.list_sessions(job.account_id)
            except Exception:
                await self.storage.update_runtime_state(rt.id, RuntimeState.UNKNOWN)
                await self.storage.update_account_status(
                    job.account_id,
                    status=AccountStatus.FROZEN,
                    frozen_provider_mode=current_mode,
                )
                self._delete_job_env_vault_ref(job)
                await self.storage.mark_job_reconciled(
                    job.id,
                    reconciler_id=reconciler_id,
                    expected_epoch=new_epoch,
                    status=JobStatus.INTERRUPTED,
                    cleanup_state=CleanupState.CLEANUP_UNKNOWN,
                    error_code="RECONCILE_PROVIDER_ERROR",
                    error_message="Unable to inspect remote sessions; account frozen",
                    actual_cu=self._compute_elapsed_cu(
                        accelerator=job_accel,
                        start_ts=job.started_at or job.created_at,
                        estimated_cu=job.estimated_cu,
                        cleanup_state=CleanupState.CLEANUP_UNKNOWN,
                    ),
                )
                reconciled_ids.append(job.id)
                continue

            proven = [
                s
                for s in remote_sessions
                if (rt.provider_runtime_id and s.endpoint_id == rt.provider_runtime_id)
                or s.local_name == rt.attempt_token
            ]
            untracked = [s for s in remote_sessions if s.local_name is None]

            if proven:
                await self.storage.record_late_provider_runtime_id(rt.id, proven[0].endpoint_id)
                rec_rel_owner = f"reconciler:{self.settings.worker_id}:{job.id[:8]}"
                cleanup_state = await self._bounded_cleanup(
                    account_id=job.account_id,
                    job_id=job.id,
                    rt_id=rt.id,
                    attempt_token=rt.attempt_token,
                    endpoint_id=proven[0].endpoint_id,
                    release_owner=rec_rel_owner,
                )
                if cleanup_state == CleanupState.CLEANUP_PENDING:
                    continue
                if cleanup_state != CleanupState.RELEASED:
                    await self.storage.update_account_status(
                        job.account_id,
                        status=AccountStatus.FROZEN,
                        frozen_provider_mode=current_mode,
                    )
                self._delete_job_env_vault_ref(job)
                await self.storage.mark_job_reconciled(
                    job.id,
                    reconciler_id=reconciler_id,
                    expected_epoch=new_epoch,
                    status=JobStatus.INTERRUPTED,
                    cleanup_state=cleanup_state,
                    error_code="LEASE_EXPIRED_RECONCILED",
                    error_message="Worker crashed; proven runtime reconciled",
                    actual_cu=self._compute_elapsed_cu(
                        accelerator=job_accel,
                        start_ts=job.started_at or job.created_at,
                        estimated_cu=job.estimated_cu,
                        cleanup_state=cleanup_state,
                    ),
                )
            elif rt.provider_runtime_id is None:
                # In-flight creation could still materialize remotely after lease expiry;
                # fail closed and freeze account until verified.
                await self.storage.update_runtime_state(rt.id, RuntimeState.UNKNOWN)
                await self.storage.update_account_status(
                    job.account_id,
                    status=AccountStatus.FROZEN,
                    frozen_provider_mode=current_mode,
                )
                err_code = (
                    "AMBIGUOUS_REMOTE_OWNERSHIP"
                    if untracked
                    else "CREATING_LEASE_EXPIRED_UNCONFIRMED"
                )
                err_msg = (
                    "Untracked remote session detected during creating-crash; "
                    "account frozen for manual verification"
                    if untracked
                    else "Worker lease expired during runtime creation; in-flight provisioning "
                    "outcome unconfirmed; account frozen for safety"
                )
                self._delete_job_env_vault_ref(job)
                await self.storage.mark_job_reconciled(
                    job.id,
                    reconciler_id=reconciler_id,
                    expected_epoch=new_epoch,
                    status=JobStatus.INTERRUPTED,
                    cleanup_state=CleanupState.CLEANUP_UNKNOWN,
                    error_code=err_code,
                    error_message=err_msg,
                    actual_cu=self._compute_elapsed_cu(
                        accelerator=job_accel,
                        start_ts=job.started_at or job.created_at,
                        estimated_cu=job.estimated_cu,
                        cleanup_state=CleanupState.CLEANUP_UNKNOWN,
                    ),
                )
            else:
                # Known provider_runtime_id not in single list_sessions: explicitly stop + verify
                rec_rel_owner = f"reconciler:{self.settings.worker_id}:{job.id[:8]}"
                cleanup_state = await self._bounded_cleanup(
                    account_id=job.account_id,
                    job_id=job.id,
                    rt_id=rt.id,
                    attempt_token=rt.attempt_token,
                    endpoint_id=rt.provider_runtime_id,
                    release_owner=rec_rel_owner,
                )
                if cleanup_state == CleanupState.CLEANUP_PENDING:
                    continue
                if cleanup_state != CleanupState.RELEASED:
                    await self.storage.update_account_status(
                        job.account_id,
                        status=AccountStatus.FROZEN,
                        frozen_provider_mode=current_mode,
                    )
                self._delete_job_env_vault_ref(job)
                await self.storage.mark_job_reconciled(
                    job.id,
                    reconciler_id=reconciler_id,
                    expected_epoch=new_epoch,
                    status=JobStatus.INTERRUPTED,
                    cleanup_state=cleanup_state,
                    error_code="LEASE_EXPIRED_GONE"
                    if cleanup_state == CleanupState.RELEASED
                    else "LEASE_EXPIRED_CLEANUP_UNKNOWN",
                    error_message="Worker crashed; remote runtime stop confirmed"
                    if cleanup_state == CleanupState.RELEASED
                    else "Worker crashed; remote runtime release unconfirmed; account frozen",
                    actual_cu=self._compute_elapsed_cu(
                        accelerator=job_accel,
                        start_ts=job.started_at or job.created_at,
                        estimated_cu=job.estimated_cu,
                        cleanup_state=cleanup_state,
                    ),
                )
            reconciled_ids.append(job.id)
        # Independently pursue UNKNOWN/STOPPING runtimes whose jobs are already terminal (R-03)
        await self._reconcile_unconfirmed_runtimes()
        return reconciled_ids

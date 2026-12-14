"""FastAPI v1 REST + SSE routes delegating strictly to ControlPlaneServices."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from typing import Annotated, Any
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, Header, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from sse_starlette.sse import EventSourceResponse

from colab_casa.models import (
    TERMINAL_JOB_STATUSES,
    AccountRecord,
    ApiKeyRecord,
    ArtifactRecord,
    CheckpointRecord,
    CreateAccountRequest,
    CreateApiKeyRequest,
    CreateApiKeyResponse,
    CreateEndpointRequest,
    CreateWebhookRequest,
    CreateWebhookResponse,
    EndpointChatRequest,
    EndpointChatResponse,
    EndpointEmbeddingsRequest,
    EndpointEmbeddingsResponse,
    EndpointRerankRequest,
    EndpointRerankResponse,
    ErrorResponse,
    EstimateFitRequest,
    EstimateFitResponse,
    JobRecord,
    ModelEndpointRecord,
    ModelPresetInfo,
    RunTemplateRequest,
    RuntimeRecord,
    SubmitJobRequest,
    TemplateInfo,
    UsageSnapshot,
    WebhookDeliveryRecord,
    WebhookRecord,
    WebhookTestResponse,
)
from colab_casa.services import ControlPlaneServices, ServiceError

router = APIRouter()


def get_services(request: Request) -> ControlPlaneServices:
    return request.app.state.services  # type: ignore[no-any-return]


def require_scope(scope: str | None = None) -> Any:
    async def _dep(
        services: Annotated[ControlPlaneServices, Depends(get_services)],
        authorization: Annotated[str | None, Header()] = None,
    ) -> ApiKeyRecord:
        if not authorization or not authorization.lower().startswith("bearer "):
            raise ServiceError(
                "UNAUTHORIZED", "Missing Bearer API key", status_code=401
            )
        token = authorization[7:].strip()
        return await services.authenticate_api_key(token, required_scope=scope)

    return Depends(_dep)


async def service_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ServiceError)
    body = ErrorResponse(
        error_code=exc.error_code, message=exc.message, retryable=exc.retryable
    )
    return JSONResponse(status_code=exc.status_code, content=body.model_dump())


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/api/v1/providers")
async def list_providers(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("jobs:read")],
) -> list[dict[str, Any]]:
    return [
        {
            "name": cap.name,
            "supports_usage_query": cap.supports_usage_query,
            "supports_session_list": cap.supports_session_list,
            "supports_named_sessions": cap.supports_named_sessions,
            "supports_gpu_selection": cap.supports_gpu_selection,
            "supports_file_transfer": cap.supports_file_transfer,
            "supports_endpoints": cap.supports_endpoints,
            "supports_persistent_background_process": cap.supports_persistent_background_process,
            "billing_unit": cap.billing_unit,
            "execution_model": cap.execution_model,
            "accelerators": list(cap.accelerators),
        }
        for cap in services.list_providers()
    ]


@router.post("/api/v1/api-keys", response_model=CreateApiKeyResponse, status_code=201)
async def create_api_key(
    req: CreateApiKeyRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("admin")],
) -> CreateApiKeyResponse:
    return await services.create_api_key(req)


@router.get("/api/v1/api-keys", response_model=list[ApiKeyRecord])
async def list_api_keys(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("admin")],
) -> list[ApiKeyRecord]:
    return await services.list_api_keys()


@router.post("/api/v1/api-keys/{key_id}/revoke", response_model=ApiKeyRecord)
async def revoke_api_key(
    key_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("admin")],
) -> ApiKeyRecord:
    return await services.revoke_api_key(key_id)


@router.post("/api/v1/accounts", response_model=AccountRecord, status_code=201)
async def create_account(
    req: CreateAccountRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("admin")],
) -> AccountRecord:
    return await services.create_account(req)


@router.get("/api/v1/accounts", response_model=list[AccountRecord])
async def list_accounts(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("jobs:read")],
) -> list[AccountRecord]:
    return await services.list_accounts()


@router.post("/api/v1/accounts/{account_id}/usage/sync", response_model=UsageSnapshot)
async def sync_account_usage(
    account_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("jobs:read")],
) -> UsageSnapshot:
    return await services.sync_account_usage(account_id)


@router.post("/api/v1/accounts/{account_id}/unfreeze", response_model=AccountRecord)
async def unfreeze_account(
    account_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("admin")],
) -> AccountRecord:
    return await services.unfreeze_account(account_id)


@router.get("/api/v1/templates", response_model=list[TemplateInfo])
async def list_templates(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("jobs:read")],
) -> list[TemplateInfo]:
    return services.list_templates()


@router.get("/api/v1/estimator/presets", response_model=list[ModelPresetInfo])
async def list_estimator_presets(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("jobs:read")],
) -> list[ModelPresetInfo]:
    return services.list_model_presets()


@router.post("/api/v1/estimator/check", response_model=EstimateFitResponse)
async def check_model_fit(
    req: EstimateFitRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("jobs:read")],
) -> EstimateFitResponse:
    return await services.estimate_model_fit(req)


@router.get("/api/v1/templates/{name}", response_model=TemplateInfo)
async def get_template(
    name: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("jobs:read")],
) -> TemplateInfo:
    return services.get_template(name)


@router.post("/api/v1/templates/{name}/run", response_model=JobRecord, status_code=202)
async def run_template(
    name: str,
    req: RunTemplateRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("jobs:write")],
) -> JobRecord:
    job, _created = await services.run_template(name, req)
    return job


@router.post("/api/v1/uploads", response_model=ArtifactRecord, status_code=201)
async def upload_staged_input(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("jobs:write")],
    file: Annotated[UploadFile, File(...)],
) -> ArtifactRecord:
    max_bytes = services.settings.max_artifact_bytes
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(65_536)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ServiceError(
                "ARTIFACT_TOO_LARGE",
                f"Upload exceeds max size of {max_bytes} bytes",
                status_code=413,
            )
        chunks.append(chunk)
    return await services.upload_staged_input(
        file.filename or "input.bin", b"".join(chunks)
    )


@router.post("/api/v1/jobs/{job_id}/artifacts", response_model=ArtifactRecord, status_code=201)
async def upload_job_artifact(
    job_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("jobs:write")],
    file: Annotated[UploadFile, File(...)],
) -> ArtifactRecord:
    max_bytes = services.settings.max_artifact_bytes
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(65_536)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ServiceError(
                "ARTIFACT_TOO_LARGE",
                f"Artifact exceeds max size of {max_bytes} bytes",
                status_code=413,
            )
        chunks.append(chunk)
    return await services.upload_job_artifact(
        job_id, file.filename or "upload.bin", b"".join(chunks)
    )


@router.get("/api/v1/jobs/{job_id}/artifacts", response_model=list[ArtifactRecord])
async def list_job_artifacts(
    job_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("jobs:read")],
) -> list[ArtifactRecord]:
    return await services.list_job_artifacts(job_id)


def _content_disposition_attachment(filename: str) -> str:
    clean = filename.replace('"', "").replace("\r", "").replace("\n", "") or "download.bin"
    ascii_fallback = clean.encode("ascii", "ignore").decode("ascii").strip() or "download.bin"
    encoded = quote(clean, safe="")
    return f"attachment; filename=\"{ascii_fallback}\"; filename*=UTF-8''{encoded}"


@router.post("/api/v1/jobs/{job_id}/checkpoints", response_model=CheckpointRecord, status_code=201)
async def upload_job_checkpoint(
    job_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("jobs:write")],
    file: Annotated[UploadFile, File(...)],
    step: Annotated[int, Query(ge=0, le=9_223_372_036_854_775_807)] = 0,
) -> CheckpointRecord:
    max_bytes = services.settings.max_artifact_bytes
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(65_536)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ServiceError(
                "ARTIFACT_TOO_LARGE",
                f"Checkpoint exceeds max size of {max_bytes} bytes",
                status_code=413,
            )
        chunks.append(chunk)
    return await services.upload_job_checkpoint(
        job_id, step, file.filename or "checkpoint.bin", b"".join(chunks)
    )


@router.get("/api/v1/jobs/{job_id}/checkpoints", response_model=list[CheckpointRecord])
async def list_job_checkpoints(
    job_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("jobs:read")],
) -> list[CheckpointRecord]:
    return await services.list_job_checkpoints(job_id)


@router.get("/api/v1/checkpoints/{checkpoint_id}/download")
async def download_checkpoint(
    checkpoint_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("jobs:read")],
) -> Response:
    ckpt, data = await services.get_checkpoint_bytes(checkpoint_id)
    fname = str(ckpt.metadata.get("filename") or f"checkpoint_{ckpt.step}.bin")
    return Response(
        content=data,
        media_type="application/octet-stream",
        headers={"Content-Disposition": _content_disposition_attachment(fname)},
    )


@router.get("/api/v1/artifacts/{artifact_id}/download")
async def download_artifact(
    artifact_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("jobs:read")],
) -> Response:
    if services.settings.artifact_backend == "local":
        art, path = await services.get_artifact_file(artifact_id)
        return FileResponse(path=path, filename=art.filename, media_type="application/octet-stream")
    art, data = await services.get_artifact_bytes(artifact_id)
    return Response(
        content=data,
        media_type="application/octet-stream",
        headers={"Content-Disposition": _content_disposition_attachment(art.filename)},
    )


@router.post("/api/v1/jobs", response_model=JobRecord, status_code=202)
async def submit_job(
    req: SubmitJobRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("jobs:write")],
) -> JobRecord:
    job, _created = await services.submit_job(req)
    return job


@router.get("/api/v1/jobs", response_model=list[JobRecord])
async def list_jobs(
    response: Response,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("jobs:read")],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    status: Annotated[str | None, Query(max_length=64)] = None,
    account_id: Annotated[str | None, Query(max_length=128)] = None,
    template_name: Annotated[str | None, Query(max_length=128)] = None,
    q: Annotated[str | None, Query(max_length=200)] = None,
) -> list[JobRecord]:
    items, total = await services.list_jobs_page(
        limit=limit,
        offset=offset,
        status=status,
        account_id=account_id,
        template_name=template_name,
        q=q,
    )
    response.headers["X-Total-Count"] = str(total)
    response.headers["X-Page-Limit"] = str(limit)
    response.headers["X-Page-Offset"] = str(offset)
    return items


@router.get("/api/v1/jobs/{job_id}", response_model=JobRecord)
async def get_job(
    job_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("jobs:read")],
) -> JobRecord:
    return await services.get_job(job_id)


@router.post("/api/v1/jobs/{job_id}/cancel", response_model=JobRecord)
async def cancel_job(
    job_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("jobs:write")],
) -> JobRecord:
    return await services.cancel_job(job_id)


@router.get("/api/v1/jobs/{job_id}/logs")
async def get_job_logs(
    job_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("jobs:read")],
    offset: Annotated[int, Query(ge=0)] = 0,
    limit_bytes: Annotated[int, Query(ge=1, le=262_144)] = 65_536,
) -> dict[str, Any]:
    await services.get_job(job_id)
    content, next_offset = services.read_job_logs(job_id, offset=offset, limit_bytes=limit_bytes)
    return {"job_id": job_id, "offset": offset, "next_offset": next_offset, "content": content}


@router.get("/api/v1/jobs/{job_id}/logs/stream")
async def stream_job_logs(
    job_id: str,
    request: Request,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("jobs:read")],
) -> EventSourceResponse:
    await services.get_job(job_id)

    async def _event_gen() -> AsyncGenerator[dict[str, str]]:
        offset = 0
        while not await request.is_disconnected():
            while True:
                content, next_offset = services.read_job_logs(job_id, offset=offset)
                if not content:
                    break
                offset = next_offset
                yield {"event": "log", "data": content}
            job = await services.get_job(job_id)
            if job.status in TERMINAL_JOB_STATUSES:
                # Drain any remaining tail written right before terminal transition
                while True:
                    content, next_offset = services.read_job_logs(job_id, offset=offset)
                    if not content:
                        break
                    offset = next_offset
                    yield {"event": "log", "data": content}
                yield {"event": "done", "data": job.status.value}
                break
            await asyncio.sleep(0.25)

    return EventSourceResponse(_event_gen())


@router.get("/api/v1/runtimes", response_model=list[RuntimeRecord])
async def list_runtimes(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("jobs:read")],
    active_only: bool = False,
) -> list[RuntimeRecord]:
    return await services.list_runtimes(active_only=active_only)


@router.post("/api/v1/runtimes/{runtime_id}/stop", response_model=RuntimeRecord)
async def stop_runtime(
    runtime_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("jobs:write")],
) -> RuntimeRecord:
    return await services.stop_runtime(runtime_id)


# --- Webhooks ---


@router.get("/api/v1/webhooks", response_model=list[WebhookRecord])
async def list_webhooks(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("webhooks:manage")],
) -> list[WebhookRecord]:
    return await services.list_webhooks()


@router.post("/api/v1/webhooks", response_model=CreateWebhookResponse, status_code=201)
async def create_webhook(
    req: CreateWebhookRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("webhooks:manage")],
) -> CreateWebhookResponse:
    return await services.create_webhook(req)


@router.delete("/api/v1/webhooks/{webhook_id}", status_code=204)
async def delete_webhook(
    webhook_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("webhooks:manage")],
) -> None:
    await services.delete_webhook(webhook_id)


@router.post("/api/v1/webhooks/{webhook_id}/test", response_model=WebhookTestResponse)
async def test_webhook(
    webhook_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("webhooks:manage")],
) -> WebhookTestResponse:
    return await services.test_webhook(webhook_id)


@router.get(
    "/api/v1/webhooks/{webhook_id}/deliveries",
    response_model=list[WebhookDeliveryRecord],
)
async def list_webhook_deliveries(
    webhook_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("webhooks:manage")],
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> list[WebhookDeliveryRecord]:
    return await services.list_webhook_deliveries(webhook_id, limit=limit)


# --- On-Demand Scale-to-Zero Model Endpoints ---


@router.get("/api/v1/endpoints", response_model=list[ModelEndpointRecord])
async def list_endpoints(
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("jobs:read")],
) -> list[ModelEndpointRecord]:
    return await services.list_endpoints()


@router.post("/api/v1/endpoints", response_model=ModelEndpointRecord, status_code=201)
async def create_endpoint(
    req: CreateEndpointRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("endpoints:manage")],
) -> ModelEndpointRecord:
    return await services.create_endpoint(req)


@router.delete("/api/v1/endpoints/{endpoint_id}", status_code=204)
async def delete_endpoint(
    endpoint_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("endpoints:manage")],
) -> None:
    await services.delete_endpoint(endpoint_id)


@router.post("/api/v1/endpoints/{endpoint_id}/wake", response_model=ModelEndpointRecord)
async def wake_endpoint(
    endpoint_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("endpoints:invoke")],
) -> ModelEndpointRecord:
    return await services.wake_endpoint(endpoint_id)


@router.post("/api/v1/endpoints/{endpoint_id}/sleep", response_model=ModelEndpointRecord)
async def sleep_endpoint(
    endpoint_id: str,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("endpoints:manage")],
) -> ModelEndpointRecord:
    return await services.sleep_endpoint(endpoint_id)


@router.post(
    "/api/v1/endpoints/{endpoint_id}/embeddings",
    response_model=EndpointEmbeddingsResponse,
)
async def endpoint_embeddings(
    endpoint_id: str,
    req: EndpointEmbeddingsRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("endpoints:invoke")],
) -> EndpointEmbeddingsResponse:
    return await services.invoke_endpoint_embeddings(endpoint_id, req)


@router.post(
    "/api/v1/endpoints/{endpoint_id}/rerank",
    response_model=EndpointRerankResponse,
)
async def endpoint_rerank(
    endpoint_id: str,
    req: EndpointRerankRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("endpoints:invoke")],
) -> EndpointRerankResponse:
    return await services.invoke_endpoint_rerank(endpoint_id, req)


@router.post(
    "/api/v1/endpoints/{endpoint_id}/chat/completions",
    response_model=EndpointChatResponse,
)
async def endpoint_chat_completions(
    endpoint_id: str,
    req: EndpointChatRequest,
    services: Annotated[ControlPlaneServices, Depends(get_services)],
    _auth: Annotated[ApiKeyRecord, require_scope("endpoints:invoke")],
) -> EndpointChatResponse:
    return await services.invoke_endpoint_chat(endpoint_id, req)

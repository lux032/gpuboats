from typing import Any

import httpx
import pytest

from gpu_boats.app import _BodySizeLimitMiddleware


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "mime", "size", "status"),
    [
        ("audio/stem-fission", "audio/wav", 72_642_712, 204),
        ("audio/cleaninvert", "audio/wav", 128 * 1024**2, 204),
        ("audio/cleaninvert", "audio/wav", 128 * 1024**2 + 1, 413),
        ("audio/stem-fission", "application/json", 3_000_000, 413),
        ("embeddings", "audio/wav", 3_000_000, 413),
        ("audio/unknown", "audio/wav", 3_000_000, 413),
    ],
)
async def test_audio_limit(path: str, mime: str, size: int, status: int) -> None:
    async def accept(scope: Any, receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    app = _BodySizeLimitMiddleware(accept, max_json_bytes=2**21, max_upload_bytes=2**24)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app)) as client:
        res = await client.post(
            f"http://test/api/v1/endpoints/ep-audio-l4/{path}",
            headers={"Content-Type": mime, "Content-Length": str(size)},
        )
    assert res.status_code == status

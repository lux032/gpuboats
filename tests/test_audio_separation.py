import sqlite3
from pathlib import Path

import pytest

from gpu_boats.endpoints import _build_remote_worker_script
from gpu_boats.estimator import preflight_endpoint_model
from gpu_boats.models import EndpointPreflightRequest, ModelEndpointRecord


@pytest.mark.asyncio
@pytest.mark.parametrize("accelerator,ok", [("T4", False), ("L4", True)])
async def test_audio_preflight(accelerator: str, ok: bool) -> None:
    result = await preflight_endpoint_model(
        EndpointPreflightRequest(
            model_name="facebook/stem-fission", capability="audio", accelerator=accelerator
        )
    )
    assert result.resolved_engine == "audio"
    assert (not result.blockers) == ok


def test_audio_worker() -> None:
    ep = ModelEndpointRecord.model_validate(
        dict(id="ep-audio", name="audio", capability="audio", account_id="test",
             accelerator="L4", model_name="facebook/stem-fission", created_at=0, updated_at=0)
    )
    script = _build_remote_worker_script(ep)
    compile(script, "audio_worker", "exec")
    assert 'quality="highest"' in script and "torch.bfloat16" in script
    assert "normalize" in script and 'subtype="FLOAT"' in script
    assert "127.0.0.1" in script and "X-Worker-Token" in script


@pytest.mark.asyncio
async def test_audio_upgrade_preserves_adoption(tmp_path: Path) -> None:
    from gpu_boats.storage import SCHEMA_SQL, Storage

    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA_SQL.replace("'image','audio'", "'image'"))
    conn.execute("INSERT INTO accounts(id,provider,label,created_at) VALUES('ab','colab','ab',0)")
    conn.execute(
        "INSERT INTO model_endpoints(id,name,capability,account_id,model_name,"
        "adopted_external,created_at,updated_at) VALUES('ep','ep','llm','ab','ab/cd',1,0,0)"
    )
    conn.commit()
    conn.close()
    store = Storage(path)
    await store.open()
    try:
        ep = await store.get_endpoint("ep")
        assert ep and ep.adopted_external
    finally:
        await store.close()

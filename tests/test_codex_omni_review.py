"""Regression tests for Codex review findings (c5c1b28..HEAD)."""

from __future__ import annotations

import base64
import importlib.util
import sys
import types
import warnings
from collections import deque
from pathlib import Path
from typing import Any

import pytest

from gpu_boats.endpoints import _build_remote_worker_script
from gpu_boats.models import ModelEndpointRecord
from gpu_boats.storage import now_ms

REPO_ROOT = Path(__file__).resolve().parent.parent
OMNI_RUN_PY = REPO_ROOT / "templates" / "omni-realtime-eval" / "run.py"


def _load_omni_run_module() -> Any:
    spec = importlib.util.spec_from_file_location("omni_realtime_eval_run", OMNI_RUN_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_stream_frames_jsonl_caps_and_line_numbers(tmp_path: Path) -> None:
    mod = _load_omni_run_module()

    # Stops cleanly at max_frames without reading or failing on invalid JSON past max_frames (P1-6)
    f_ok = tmp_path / "frames.jsonl"
    f_ok.write_text(
        '{"id": "1", "prompt": "frame 1"}\n'
        "\n"
        '{"id": "2", "prompt": "frame 2"}\n'
        "{not-valid-json-after-limit\n",
        encoding="utf-8",
    )
    rows = mod._stream_frames_jsonl(f_ok, max_frames=2)
    assert len(rows) == 2
    assert rows[0]["id"] == "1"
    assert rows[1]["id"] == "2"

    # Reports exact 1-based line number on invalid JSON within limit
    f_bad = tmp_path / "bad.jsonl"
    f_bad.write_text('{"id": "1"}\nnot-json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        mod._stream_frames_jsonl(f_bad, max_frames=5)

    # Rejects non-dict JSON line
    f_arr = tmp_path / "arr.jsonl"
    f_arr.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a JSON object"):
        mod._stream_frames_jsonl(f_arr, max_frames=5)


def test_decode_inline_image_caps_and_decompression_bomb(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_omni_run_module()

    class _FakeBombWarning(UserWarning):
        pass

    class _FakeImageObj:
        def __init__(self, size: tuple[int, int]) -> None:
            self.size = size
            self.closed = False

        def __enter__(self) -> _FakeImageObj:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def convert(self, _mode: str) -> _FakeImageObj:
            return _FakeImageObj(self.size)

        def close(self) -> None:
            self.closed = True

    next_behavior: dict[str, Any] = {"size": (640, 480), "bomb": False}

    fake_image_mod: Any = types.ModuleType("PIL.Image")
    fake_image_mod.MAX_IMAGE_PIXELS = None
    fake_image_mod.DecompressionBombWarning = _FakeBombWarning

    def _fake_open(_bio: Any) -> _FakeImageObj:
        if next_behavior["bomb"]:
            warnings.warn("decompression bomb", _FakeBombWarning, stacklevel=2)
        return _FakeImageObj(next_behavior["size"])

    fake_image_mod.open = _fake_open
    fake_pil: Any = types.ModuleType("PIL")
    fake_pil.Image = fake_image_mod
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", fake_image_mod)

    payload = base64.b64encode(b"fake-png-bytes").decode("ascii")
    budget = {"decoded_rgb_bytes": 0}

    # 1. Valid image decodes and tracks RGB memory budget
    img = mod._decode_inline_image(f"data:image/png;base64,{payload}", budget)
    assert img.size == (640, 480)
    assert budget["decoded_rgb_bytes"] == 640 * 480 * 3

    # 2. Oversized dimension rejected before conversion
    next_behavior["size"] = (4096, 1024)
    with pytest.raises(ValueError, match="exceed max allowed"):
        mod._decode_inline_image(payload, budget)

    # 3. Decompression bomb warning escalated to error
    next_behavior["size"] = (640, 480)
    next_behavior["bomb"] = True
    with pytest.raises(_FakeBombWarning):
        mod._decode_inline_image(payload, budget)

    # 4. Cumulative decoded RGB memory cap enforced
    next_behavior["bomb"] = False
    budget["decoded_rgb_bytes"] = mod.MAX_CUMULATIVE_RGB_BYTES - 100
    with pytest.raises(ValueError, match="Cumulative decoded frame RGB memory"):
        mod._decode_inline_image(payload, budget)


def test_multimodal_prompt_alignment_and_strict_proactive_validation() -> None:
    mod = _load_omni_run_module()

    captured_messages: list[Any] = []

    class _FakeProcessor:
        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
        ) -> str:
            assert tokenize is False
            assert add_generation_prompt is True
            captured_messages.append(messages)
            return "<|vision_start|><|image_pad|><|vision_end|>prompt"

    history: deque[tuple[str, Any | None, str]] = deque(
        [("[t=0s]\nprev frame", "IMG_PREV", '{"action":"SILENCE","message":""}')]
    )
    prompt, imgs = mod._build_conversation_prompt(
        processor=_FakeProcessor(),
        system_prefix="SYS",
        history=history,
        current_text="[t=1s]\nnow frame",
        current_image="IMG_NOW",
    )
    assert "<|image_pad|>" in prompt
    assert imgs == ["IMG_PREV", "IMG_NOW"]
    assert captured_messages[0][1]["content"][0] == {"type": "image"}
    assert captured_messages[0][3]["content"][0] == {"type": "image"}

    # Fail closed if image supplied with processor missing apply_chat_template (P1-3)
    with pytest.raises(RuntimeError, match="apply_chat_template"):
        mod._build_conversation_prompt(
            processor=object(),
            system_prefix="SYS",
            history=deque(),
            current_text="[t=0s]",
            current_image="IMG_NOW",
        )

    # Strict tutor_proactive JSON validation (P3-1)
    assert mod._parse_tutor_proactive_output('{"action":"SPEAK","message":"Click Save"}') == (
        "SPEAK",
        True,
        None,
    )
    assert mod._parse_tutor_proactive_output('```json\n{"action":"silence","message":""}\n```') == (
        "SILENCE",
        True,
        None,
    )
    act, ok, err = mod._parse_tutor_proactive_output("I think you should SPEAK now")
    assert act is None and ok is False and err is not None and err.startswith("invalid_json")

    assert mod._parse_version_tuple("0.8.5") < mod.MIN_VLLM_VERSION
    assert mod._parse_version_tuple("0.11.2") >= mod.MIN_VLLM_VERSION


def test_endpoint_worker_rejects_multimodal_content_and_install_sh_parity() -> None:
    ts = now_ms()
    ep = ModelEndpointRecord(
        id="ep-text",
        name="Text Chat",
        capability="llm",
        engine="vllm",
        account_id="acc-1",
        model_name="Qwen/Qwen3.5-4B",
        created_at=ts,
        updated_at=ts,
    )
    script = _build_remote_worker_script(ep)
    assert "multimodal_content_unsupported" in script
    assert "isinstance(x.get('content'), str)" in script

    # Byte-for-byte parity between root install.sh and website copy
    root_sh = (REPO_ROOT / "install.sh").read_bytes()
    site_sh = (REPO_ROOT / "site" / "public" / "install.sh").read_bytes()
    assert root_sh == site_sh
    assert "--overwrite-env" in root_sh.decode("utf-8")

    # P1-1 permanent guard: .gitignore must anchor /data/ so site/src/data/ stays tracked
    gitignore_lines = [
        line.strip() for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    ]
    assert "data/" not in gitignore_lines
    assert "/data/" in gitignore_lines
    for fname in ("models.ts", "estimator.ts", "i18n.ts", "megaMenuData.ts", "docsNav.ts"):
        assert (REPO_ROOT / "site" / "src" / "data" / fname).is_file()

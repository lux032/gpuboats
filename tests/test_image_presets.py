"""Unit tests for curated image presets and ComfyUI workflow builders."""

from __future__ import annotations

import pytest

from gpu_boats.image_presets import (
    build_comfyui_api_workflow,
    get_image_preset,
    list_image_presets,
    serialize_image_preset,
)


def test_list_image_presets_contains_four_curated_models() -> None:
    presets = list_image_presets()
    ids = [p.id for p in presets]
    assert ids == ["wai-anima", "anima-turbo", "wai-illustrious", "qwen-image-2.1"]
    qwen = get_image_preset("qwen-image-2.1")
    assert qwen is not None
    assert qwen.t4_risky is True
    assert "edit" in qwen.supported_modes
    assert get_image_preset("Qwen/Qwen-Image-2.1") == qwen


def test_serialize_image_preset_exposes_assets_and_modes() -> None:
    preset = get_image_preset("wai-anima")
    assert preset is not None
    payload = serialize_image_preset(preset)
    assert payload["id"] == "wai-anima"
    assert payload["supported_modes"] == ["txt2img", "img2img"]
    assert len(payload["assets"]) == 3
    assert any(a["shared"] is True for a in payload["assets"])


def test_build_comfyui_workflow_txt2img_anima_and_sdxl() -> None:
    anima = build_comfyui_api_workflow(
        "wai-anima",
        mode="txt2img",
        prompt="1girl, kita ikuyo",
        seed=12345,
        batch_size=2,
    )
    assert anima["1"]["class_type"] == "UNETLoader"
    assert anima["2"]["class_type"] == "CLIPLoader"
    assert anima["6"]["inputs"]["batch_size"] == 2
    assert anima["7"]["inputs"]["seed"] == 12345
    assert anima["7"]["inputs"]["denoise"] == 1.0

    sdxl = build_comfyui_api_workflow(
        "wai-illustrious",
        mode="txt2img",
        prompt="1girl, solo",
        width=1024,
        height=1024,
    )
    assert sdxl["1"]["class_type"] == "CheckpointLoaderSimple"
    assert sdxl["4"]["inputs"]["width"] == 1024
    assert sdxl["5"]["inputs"]["sampler_name"] == "euler_ancestral"


def test_build_comfyui_workflow_img2img_and_qwen_edit() -> None:
    img2img = build_comfyui_api_workflow(
        "wai-illustrious",
        mode="img2img",
        prompt="anime portrait",
        denoise=0.65,
        input_image_name="ref.png",
    )
    assert img2img["10"]["class_type"] == "LoadImage"
    assert img2img["10"]["inputs"]["image"] == "ref.png"
    assert img2img["5"]["inputs"]["denoise"] == pytest.approx(0.65)

    edit = build_comfyui_api_workflow(
        "qwen-image-2.1",
        mode="edit",
        prompt="change outfit to leather jacket",
        input_image_name="ref.png",
    )
    assert edit["4"]["class_type"] == "TextEncodeQwenImageEdit"
    assert edit["10"]["inputs"]["image"] == "ref.png"


def test_build_comfyui_workflow_rejects_unsupported_mode_or_missing_input() -> None:
    with pytest.raises(ValueError, match="does not support mode"):
        build_comfyui_api_workflow(
            "wai-anima",
            mode="edit",
            prompt="edit something",
            input_image_name="ref.png",
        )
    with pytest.raises(ValueError, match="requires input_image_name"):
        build_comfyui_api_workflow(
            "wai-anima",
            mode="img2img",
            prompt="redraw",
        )
    with pytest.raises(ValueError, match="Unknown image preset"):
        build_comfyui_api_workflow("nonexistent", mode="txt2img", prompt="x")

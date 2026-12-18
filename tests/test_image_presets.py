"""Unit tests for curated/custom media presets and ComfyUI workflow builders."""

from __future__ import annotations

import pytest

from gpu_boats.image_presets import (
    COMFYUI_FAMILY_REQUIRED_NODES,
    MINIMAX_H3_CLIP_TYPE,
    build_comfyui_api_workflow,
    build_custom_model_preset,
    evaluate_preset_accelerator_fit,
    get_image_preset,
    list_image_presets,
    resolve_preset_assets,
    serialize_image_preset,
)


def test_list_image_presets_contains_five_curated_models() -> None:
    presets = list_image_presets()
    ids = [p.id for p in presets]
    assert ids == [
        "wai-anima",
        "anima-turbo",
        "wai-illustrious",
        "qwen-image-2.1",
        "minimax-h3-image",
    ]
    qwen = get_image_preset("qwen-image-2.1")
    assert qwen is not None
    assert qwen.t4_risky is True
    assert "edit" in qwen.supported_modes
    assert get_image_preset("Qwen/Qwen-Image-2.1") == qwen

    h3 = get_image_preset("minimax-h3-image")
    assert h3 is not None
    assert h3.family == "minimax_h3_image"
    assert h3.default_steps == 6
    assert h3.default_cfg == 1.0
    assert h3.max_reference_images == 4
    assert "T4" in h3.blocked_accelerators
    assert get_image_preset("Comfy-Org/MiniMax-H3-Image") == h3
    assert get_image_preset("MiniMaxAI/MiniMax-H3-Image") == h3


def test_minimax_h3_hardware_adaptive_variant_resolution() -> None:
    h3 = get_image_preset("minimax-h3-image")
    assert h3 is not None

    g4_assets = resolve_preset_assets(h3, "G4")
    a100_assets = resolve_preset_assets(h3, "A100")
    l4_assets = resolve_preset_assets(h3, "L4")

    assert any("pruned_nvfp4.safetensors" in a.filename for a in g4_assets)
    assert any("nvfp4_awq.safetensors" in a.filename for a in g4_assets)
    assert any("pruned_int8_convrot.safetensors" in a.filename for a in a100_assets)
    assert any("minimax_h3_int8_convrot.safetensors" in a.filename for a in a100_assets)
    assert a100_assets == l4_assets

    t4_status, t4_note = evaluate_preset_accelerator_fit(h3, "T4")
    assert t4_status == "incompatible"
    assert "G4" in t4_note

    g4_status, _ = evaluate_preset_accelerator_fit(h3, "G4")
    assert g4_status == "recommended"

    payload_g4 = serialize_image_preset(h3, accelerator="G4")
    payload_a100 = serialize_image_preset(h3, accelerator="A100")
    assert payload_g4["accelerator_fit"] == "recommended"
    assert payload_g4["weights_gib"] < payload_a100["weights_gib"]
    assert payload_g4["media_kind"] == "image"
    assert payload_g4["source"] == "builtin"
    assert payload_g4["max_reference_images"] == 4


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


def test_build_comfyui_workflow_minimax_h3_t2i_and_multiref_edit() -> None:
    t2i = build_comfyui_api_workflow(
        "minimax-h3-image",
        mode="txt2img",
        prompt="a handmade plush fox in a meadow",
        width=1550,  # should snap to 32-px multiple (1568)
        height=1536,
        seed=99,
        accelerator="G4",
    )
    assert t2i["1"]["class_type"] == "UNETLoader"
    assert t2i["1"]["inputs"]["unet_name"] == "minimax_h3_image_pruned_nvfp4.safetensors"
    assert t2i["2"]["class_type"] == "CLIPLoader"
    assert t2i["2"]["inputs"]["type"] == MINIMAX_H3_CLIP_TYPE
    assert t2i["2"]["inputs"]["clip_name"] == "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
    assert t2i["4"]["class_type"] == "MiniMaxH3ImageConditioning"
    assert t2i["4"]["inputs"]["width"] % 32 == 0
    assert t2i["4"]["inputs"]["height"] == 1536
    assert t2i["5"]["class_type"] == "ConditioningZeroOut"
    assert t2i["5"]["inputs"]["conditioning"] == ["4", 0]
    assert t2i["7"]["inputs"]["steps"] == 6
    assert t2i["7"]["inputs"]["cfg"] == 1.0
    assert t2i["7"]["inputs"]["latent_image"] == ["4", 1]
    assert {n["class_type"] for n in t2i.values()} <= COMFYUI_FAMILY_REQUIRED_NODES[
        "minimax_h3_image"
    ]

    edit = build_comfyui_api_workflow(
        "minimax-h3-image",
        mode="edit",
        prompt="Put character from <Picture 1> into scene of <Picture 2> holding <Picture 3>",
        input_image_names=["ref1.png", "ref2.png", "ref3.png"],
        batch_size=2,
        accelerator="A100",
    )
    assert edit["1"]["inputs"]["unet_name"] == "minimax_h3_image_pruned_int8_convrot.safetensors"
    assert edit["R1"]["class_type"] == "LoadImage"
    assert edit["R1"]["inputs"]["image"] == "ref1.png"
    assert edit["R2"]["inputs"]["image"] == "ref2.png"
    assert edit["R3"]["inputs"]["image"] == "ref3.png"
    assert edit["4"]["inputs"]["images.image_1"] == ["R1", 0]
    assert edit["4"]["inputs"]["images.image_2"] == ["R2", 0]
    assert edit["4"]["inputs"]["images.image_3"] == ["R3", 0]
    assert edit["6"]["class_type"] == "RepeatLatentBatch"
    assert edit["6"]["inputs"]["samples"] == ["4", 1]
    assert edit["6"]["inputs"]["amount"] == 2
    assert edit["7"]["inputs"]["latent_image"] == ["6", 0]


def test_build_comfyui_workflow_with_loras_and_custom_preset() -> None:
    sdxl_lora = build_comfyui_api_workflow(
        "wai-illustrious",
        mode="txt2img",
        prompt="1girl",
        loras=[
            {"filename": "style_a.safetensors", "strength": 0.75},
            {"filename": "detail_b.safetensors", "strength": 0.5},
        ],
    )
    assert sdxl_lora["L0"]["class_type"] == "LoraLoader"
    assert sdxl_lora["L0"]["inputs"]["model"] == ["1", 0]
    assert sdxl_lora["L0"]["inputs"]["clip"] == ["1", 1]
    assert sdxl_lora["L1"]["inputs"]["model"] == ["L0", 0]
    assert sdxl_lora["L1"]["inputs"]["clip"] == ["L0", 1]
    assert sdxl_lora["2"]["inputs"]["clip"] == ["L1", 1]
    assert sdxl_lora["5"]["inputs"]["model"] == ["L1", 0]

    custom_anima = build_custom_model_preset(
        model_id="my-anima-mix",
        display_name="My Anima Mix",
        family="anima",
        repo_id="user/my-anima-mix",
        repo_file="my_anima_mix.safetensors",
        filename="my_anima_mix.safetensors",
        size_gib=4.2,
    )
    assert custom_anima.source == "custom"
    assert len(custom_anima.assets) == 3  # inherits shared TE + VAE
    dit_lora = build_comfyui_api_workflow(
        custom_anima.id,
        preset=custom_anima,
        mode="txt2img",
        prompt="1girl, twilight",
        loras=[{"filename": "anime_lora.safetensors", "strength": 0.9}],
    )
    assert dit_lora["1"]["inputs"]["unet_name"] == "my_anima_mix.safetensors"
    assert dit_lora["L0"]["class_type"] == "LoraLoaderModelOnly"
    assert dit_lora["L0"]["inputs"]["model"] == ["1", 0]
    assert dit_lora["7"]["inputs"]["model"] == ["L0", 0]


def test_build_comfyui_workflow_rejects_unsupported_mode_or_limits() -> None:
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
    with pytest.raises(ValueError, match="at most 4 reference image"):
        build_comfyui_api_workflow(
            "minimax-h3-image",
            mode="edit",
            prompt="too many",
            input_image_names=["1.png", "2.png", "3.png", "4.png", "5.png"],
        )
    with pytest.raises(ValueError, match="At most 4 LoRAs"):
        build_comfyui_api_workflow(
            "wai-anima",
            mode="txt2img",
            prompt="x",
            loras=[{"filename": f"l{i}.safetensors", "strength": 0.5} for i in range(5)],
        )
    with pytest.raises(ValueError, match="LoRA strength"):
        build_comfyui_api_workflow(
            "wai-anima",
            mode="txt2img",
            prompt="x",
            loras=[{"filename": "bad.safetensors", "strength": 2.5}],
        )

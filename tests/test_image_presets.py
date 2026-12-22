"""Unit tests for curated/custom media presets and ComfyUI workflow builders."""

from __future__ import annotations

import pytest

from gpu_boats.image_presets import (
    COMFYUI_BASE_REQUIRED_NODES,
    COMFYUI_FAMILY_REQUIRED_NODES,
    MINIMAX_H3_CLIP_TYPE,
    MOSS_IMAGE_CLIP_TYPE,
    build_comfyui_api_workflow,
    build_custom_model_preset,
    evaluate_preset_accelerator_fit,
    get_image_preset,
    list_image_presets,
    resolve_preset_assets,
    serialize_image_preset,
)


def test_list_image_presets_contains_six_curated_models() -> None:
    presets = list_image_presets()
    ids = [p.id for p in presets]
    assert ids == [
        "wai-anima",
        "anima-turbo",
        "wai-illustrious",
        "qwen-image-2.1",
        "minimax-h3-image",
        "moss-image-sft",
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

    moss = get_image_preset("moss-image-sft")
    assert moss is not None
    assert moss.family == "moss_image"
    assert moss.supported_modes == ("txt2img", "img2img")
    assert moss.default_width == 1024
    assert moss.default_height == 1536
    assert moss.default_steps == 25
    assert moss.default_cfg == 2.5
    assert moss.default_sampler == "er_sde"
    assert moss.default_scheduler == "simple"
    assert "nsfw" not in moss.default_negative_prompt.lower()
    assert moss.min_gpu_tier == "L4"
    assert moss.t4_risky is True
    assert "1536x2048" in moss.recommended_sizes
    assert "2048x2048" in moss.recommended_sizes
    assert get_image_preset("Comfy-Org/MOSS-Image") == moss
    assert get_image_preset("OpenMOSS-Team/MOSS-Image-SFT") == moss

    moss_t4_status, _ = evaluate_preset_accelerator_fit(moss, "T4")
    assert moss_t4_status == "risky"
    moss_l4_status, _ = evaluate_preset_accelerator_fit(moss, "L4")
    assert moss_l4_status == "recommended"
    moss_payload = serialize_image_preset(moss, accelerator="L4")
    assert moss_payload["weights_gib"] == pytest.approx(12.11, abs=0.02)
    assert len(moss_payload["assets"]) == 3
    moss_te = next(
        a for a in moss_payload["assets"] if a["filename"] == "qwen3.5_9b_w4a8_gptq.safetensors"
    )
    assert moss_te["repo_id"] == "Comfy-Org/MOSS-Image"
    assert moss_te["repo_file"] == "text_encoders/qwen3.5_9b_w4a8_gptq.safetensors"
    assert moss_te["shared"] is True
    assert len(moss_te["sha256"]) == 64
    assert any(
        a["repo_id"] == "Comfy-Org/MOSS-Image"
        and a["filename"] == "flux2-vae_small.safetensors"
        and a["shared"] is True
        for a in moss_payload["assets"]
    )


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


def test_build_comfyui_workflow_moss_image_t2i_img2img_lora_and_custom() -> None:
    t2i = build_comfyui_api_workflow(
        "moss-image-sft",
        mode="txt2img",
        prompt="candid portrait of a Japanese woman by window light, 35mm film",
        width=1030,  # snaps to 16-px multiple (1024)
        height=1545,  # snaps to 16-px multiple (1552)
        seed=77,
        batch_size=2,
        loras=[{"filename": "asian_portrait.safetensors", "strength": 0.7}],
    )
    assert t2i["1"]["class_type"] == "UNETLoader"
    assert t2i["1"]["inputs"]["unet_name"] == "moss_image_sft_int8_convrot.safetensors"
    assert t2i["2"]["class_type"] == "CLIPLoader"
    assert t2i["2"]["inputs"]["type"] == MOSS_IMAGE_CLIP_TYPE
    assert t2i["2"]["inputs"]["clip_name"] == "qwen3.5_9b_w4a8_gptq.safetensors"
    assert t2i["3"]["inputs"]["vae_name"] == "flux2-vae_small.safetensors"
    assert t2i["L0"]["class_type"] == "LoraLoaderModelOnly"
    assert t2i["L0"]["inputs"]["lora_name"] == "asian_portrait.safetensors"
    assert t2i["4"]["class_type"] == "CLIPTextEncode"
    assert "nsfw" not in t2i["5"]["inputs"]["text"].lower()
    assert t2i["6"]["class_type"] == "EmptyFlux2LatentImage"
    assert t2i["6"]["inputs"]["width"] == 1024
    assert t2i["6"]["inputs"]["height"] == 1552
    assert t2i["6"]["inputs"]["batch_size"] == 2
    assert t2i["7"]["inputs"]["model"] == ["L0", 0]
    assert t2i["7"]["inputs"]["steps"] == 25
    assert t2i["7"]["inputs"]["cfg"] == 2.5
    assert t2i["7"]["inputs"]["sampler_name"] == "er_sde"
    assert t2i["7"]["inputs"]["scheduler"] == "simple"
    assert t2i["8"]["class_type"] == "VAEDecode"
    assert {n["class_type"] for n in t2i.values()} <= COMFYUI_FAMILY_REQUIRED_NODES["moss_image"]

    # Tiled VAE threshold parity on both sides of 4.2 MP after 16-px alignment:
    # 2048x2048 = 4,194,304 (<= 4.2M -> VAEDecode)
    # 2041x2057 snaps to 2048x2064 = 4,227,072 (> 4.2M -> VAEDecodeTiled)
    g_2k = build_comfyui_api_workflow(
        "moss-image-sft", mode="txt2img", prompt="2k portrait", width=2048, height=2048
    )
    assert g_2k["8"]["class_type"] == "VAEDecode"

    g_tiled = build_comfyui_api_workflow(
        "moss-image-sft", mode="txt2img", prompt=">4.2MP portrait", width=2041, height=2057
    )
    assert g_tiled["6"]["inputs"]["width"] == 2048
    assert g_tiled["6"]["inputs"]["height"] == 2064
    assert g_tiled["8"]["class_type"] == "VAEDecodeTiled"
    assert {n["class_type"] for n in g_tiled.values()} <= COMFYUI_FAMILY_REQUIRED_NODES[
        "moss_image"
    ]

    img2img = build_comfyui_api_workflow(
        "moss-image-sft",
        mode="img2img",
        prompt="soft film portrait",
        width=1350,  # snaps to 1344
        height=1799,  # snaps to 1792
        denoise=0.6,
        input_image_name="ref_portrait.png",
    )
    assert img2img["10"]["class_type"] == "LoadImage"
    assert img2img["12"]["class_type"] == "ImageScale"
    assert img2img["12"]["inputs"]["width"] == 1344
    assert img2img["12"]["inputs"]["height"] == 1792
    assert img2img["11"]["class_type"] == "VAEEncode"
    assert img2img["11"]["inputs"]["vae"] == ["3", 0]
    assert img2img["7"]["inputs"]["denoise"] == pytest.approx(0.6)
    assert {n["class_type"] for n in img2img.values()} <= COMFYUI_BASE_REQUIRED_NODES

    custom_moss = build_custom_model_preset(
        model_id="moss-image-base-custom",
        display_name="MOSS-Image Base",
        family="moss_image",
        repo_id="Comfy-Org/MOSS-Image",
        repo_file="diffusion_models/moss_image_base_int8_convrot.safetensors",
        filename="moss_image_base_int8_convrot.safetensors",
        size_gib=5.04,
    )
    assert custom_moss.source == "custom"
    assert custom_moss.min_gpu_tier == "L4"
    assert custom_moss.t4_risky is True
    assert custom_moss.default_width == 1024
    assert custom_moss.default_height == 1536
    assert len(custom_moss.assets) == 3
    assert any(a.filename == "qwen3.5_9b_w4a8_gptq.safetensors" for a in custom_moss.assets)
    assert any(a.filename == "flux2-vae_small.safetensors" for a in custom_moss.assets)

    with pytest.raises(ValueError, match="does not support mode"):
        build_comfyui_api_workflow(
            "moss-image-sft",
            mode="edit",
            prompt="edit outfit",
            input_image_name="ref.png",
        )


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

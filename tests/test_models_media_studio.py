"""Unit tests for Media Studio custom model, LoRA, and async task Pydantic schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from gpu_boats.models import (
    CreateCustomMediaLoraRequest,
    CreateCustomMediaModelRequest,
    EndpointImageGenerationRequest,
    MediaGenerationTaskRecord,
    MediaLoraAttachment,
)


def test_create_custom_media_model_valid_and_invalid() -> None:
    req = CreateCustomMediaModelRequest(
        id="my-h3-finetune",
        display_name="My H3 Finetune",
        family="minimax_h3_image",
        primary_repo_id="someone/h3-finetune",
        primary_repo_file="weights/my_h3_v1.safetensors",
        size_gib=19.5,
        supported_modes=["txt2img", "edit"],
        default_steps=6,
        default_cfg=1.0,
    )
    assert req.id == "my-h3-finetune"
    assert req.primary_repo_file == "weights/my_h3_v1.safetensors"

    # Reject path traversal
    with pytest.raises(ValidationError):
        CreateCustomMediaModelRequest(
            id="bad-path",
            display_name="Bad",
            family="sdxl",
            primary_repo_id="org/repo",
            primary_repo_file="../secret.safetensors",
        )

    # Reject non-safetensors file
    with pytest.raises(ValidationError):
        CreateCustomMediaModelRequest(
            id="bad-ext",
            display_name="Bad Ext",
            family="sdxl",
            primary_repo_id="org/repo",
            primary_repo_file="model.ckpt",
        )

    # Reject unknown family
    with pytest.raises(ValidationError):
        CreateCustomMediaModelRequest.model_validate(
            {
                "id": "bad-fam",
                "display_name": "Bad Fam",
                "family": "unknown_arch",
                "primary_repo_id": "org/repo",
                "primary_repo_file": "model.safetensors",
            }
        )

    # Reject malformed HF repo_id
    with pytest.raises(ValidationError):
        CreateCustomMediaModelRequest(
            id="bad-repo",
            display_name="Bad Repo",
            family="anima",
            primary_repo_id="https://evil.com/org/repo",
            primary_repo_file="model.safetensors",
        )

    # Reject modes unsupported by the declared model family
    with pytest.raises(ValidationError):
        CreateCustomMediaModelRequest(
            id="bad-h3-mode",
            display_name="Bad H3 Mode",
            family="minimax_h3_image",
            primary_repo_id="org/repo",
            primary_repo_file="h3.safetensors",
            supported_modes=["txt2img", "img2img"],
        )

    with pytest.raises(ValidationError):
        CreateCustomMediaModelRequest(
            id="bad-sdxl-mode",
            display_name="Bad SDXL Mode",
            family="sdxl",
            primary_repo_id="org/repo",
            primary_repo_file="sdxl.safetensors",
            supported_modes=["txt2img", "edit"],
        )

    # Accept uppercase .SAFETENSORS extension
    upper_model = CreateCustomMediaModelRequest(
        id="upper-ext-model",
        display_name="Upper Ext",
        family="qwen_image",
        primary_repo_id="org/repo",
        primary_repo_file="weights/Model_V1.SAFETENSORS",
        supported_modes=["txt2img", "edit"],
    )
    assert upper_model.primary_repo_file == "weights/Model_V1.SAFETENSORS"

    upper_lora = CreateCustomMediaLoraRequest(
        id="upper-ext-lora",
        display_name="Upper LoRA",
        family="minimax_h3_image",
        repo_id="org/loras",
        repo_file="LORA_V1.SAFETENSORS",
        default_strength=0.0,
    )
    assert upper_lora.default_strength == 0.0


def test_create_custom_media_lora_and_attachment_bounds() -> None:
    lora = CreateCustomMediaLoraRequest(
        id="anime-style-v2",
        display_name="Anime Style v2",
        family="anima",
        repo_id="artist/anime-loras",
        repo_file="loras/anime_v2.safetensors",
        default_strength=0.85,
    )
    assert lora.default_strength == pytest.approx(0.85)

    with pytest.raises(ValidationError):
        CreateCustomMediaLoraRequest(
            id="bad-str",
            display_name="Too Strong",
            family="sdxl",
            repo_id="artist/loras",
            repo_file="x.safetensors",
            default_strength=2.5,
        )

    with pytest.raises(ValidationError):
        EndpointImageGenerationRequest(
            prompt="test",
            loras=[MediaLoraAttachment(lora_id=f"lora-{i}", strength=0.5) for i in range(5)],
        )

    gen = EndpointImageGenerationRequest(
        prompt="a 4k landscape",
        size="2048x2048",
        loras=[MediaLoraAttachment(lora_id="anime-style-v2", strength=-0.5)],
    )
    assert gen.resolved_dimensions(1024, 1024) == (2048, 2048)
    assert len(gen.loras) == 1


def test_media_generation_task_record_defaults() -> None:
    task = MediaGenerationTaskRecord(
        id="mtask_1",
        endpoint_id="ep-1",
        preset_id="minimax-h3-image",
        mode="txt2img",
        created_at=1000,
        updated_at=1000,
    )
    assert task.status == "queued"
    assert task.media_kind == "image"
    assert task.progress_step == 0
    assert task.progress_total == 0


def test_create_custom_moss_image_model_and_lora_validation() -> None:
    req = CreateCustomMediaModelRequest(
        id="moss-base-int8",
        display_name="MOSS-Image Base INT8",
        family="moss_image",
        primary_repo_id="Comfy-Org/MOSS-Image",
        primary_repo_file="diffusion_models/moss_image_base_int8_convrot.safetensors",
        size_gib=5.04,
        supported_modes=["txt2img", "img2img"],
        default_width=1024,
        default_height=1536,
        default_steps=25,
        default_cfg=2.5,
    )
    assert req.family == "moss_image"
    assert req.supported_modes == ["txt2img", "img2img"]

    with pytest.raises(ValidationError):
        CreateCustomMediaModelRequest(
            id="bad-moss-mode",
            display_name="Bad MOSS Mode",
            family="moss_image",
            primary_repo_id="Comfy-Org/MOSS-Image",
            primary_repo_file="diffusion_models/moss_image_base_int8_convrot.safetensors",
            supported_modes=["txt2img", "edit"],
        )

    lora = CreateCustomMediaLoraRequest(
        id="moss-asian-utopian",
        display_name="MOSS Asian Portrait",
        family="moss_image",
        repo_id="artist/moss-loras",
        repo_file="asian_utopian.safetensors",
        default_strength=0.75,
    )
    assert lora.family == "moss_image"


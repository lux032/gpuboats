"""Unit tests for GPU hunting and Image Studio Pydantic models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from gpu_boats.models import (
    AcceleratorTierSpec,
    CreateEndpointRequest,
    EndpointImageGenerationRequest,
    HuntingConfig,
)


def test_accelerator_tier_spec_normalizes_and_blocks_cpu_high_mem() -> None:
    tier = AcceleratorTierSpec(accelerator="a100", high_mem=True)
    assert tier.accelerator == "A100"
    assert tier.high_mem is True

    with pytest.raises(ValidationError, match="high_mem is only supported for GPU"):
        AcceleratorTierSpec(accelerator="CPU", high_mem=True)


def test_hunting_config_anti_abuse_bounds() -> None:
    cfg = HuntingConfig(
        enabled=True,
        inter_tier_cooldown_seconds=15,
        round_backoff_seconds=[90, 180, 300, 600],
        max_duration_seconds=3600,
    )
    assert cfg.enabled is True

    with pytest.raises(ValidationError):
        HuntingConfig(enabled=True, inter_tier_cooldown_seconds=5)

    cfg_min = HuntingConfig(
        enabled=True,
        inter_tier_cooldown_seconds=10,
        round_backoff_seconds=[60, 90, 120],
        max_duration_seconds=3600,
    )
    assert cfg_min.round_backoff_seconds == [60, 90, 120]

    with pytest.raises(ValidationError, match="between 60 and 3600"):
        HuntingConfig(enabled=True, round_backoff_seconds=[15, 120])

    with pytest.raises(ValidationError):
        HuntingConfig(enabled=True, max_duration_seconds=20000)


def test_create_image_endpoint_request_accepts_preset_and_fallback() -> None:
    req = CreateEndpointRequest(
        id="anime-studio",
        name="Anime Studio",
        capability="image",
        engine="comfyui",
        account_id="acc-colab",
        model_name="wai-anima",
        accelerator="L4",
        accelerator_fallback=[
            AcceleratorTierSpec(accelerator="L4", high_mem=False),
            AcceleratorTierSpec(accelerator="A100", high_mem=True),
            AcceleratorTierSpec(accelerator="T4", high_mem=False),
        ],
        hunting_config=HuntingConfig(enabled=True),
    )
    assert req.capability == "image"
    assert req.engine == "comfyui"
    assert req.model_name == "wai-anima"
    assert req.accelerator_fallback is not None
    assert len(req.accelerator_fallback) == 3


def test_image_generation_request_dimensions_and_bounds() -> None:
    req = EndpointImageGenerationRequest(
        model="wai-anima",
        prompt="1girl, kita ikuyo",
        size="896x1152",
        n=2,
    )
    assert req.resolved_dimensions(1024, 1024) == (896, 1152)

    with pytest.raises(ValidationError):
        EndpointImageGenerationRequest(prompt="test", n=5)

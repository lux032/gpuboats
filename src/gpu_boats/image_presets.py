"""Curated open-source image model presets and server-side ComfyUI API workflow builders."""

from __future__ import annotations

import hashlib
import struct
import zlib
from dataclasses import dataclass
from typing import Any, Literal

ImageMode = Literal["txt2img", "img2img", "edit"]
MediaKind = Literal["image", "video"]
ImageFamily = Literal["anima", "sdxl", "qwen_image", "minimax_h3_image", "moss_image"]
PresetSource = Literal["builtin", "custom"]
AcceleratorFitStatus = Literal["recommended", "compatible", "risky", "incompatible"]

COMFYUI_VERIFIED_REF = "v0.49.0"
MINIMAX_H3_CLIP_TYPE = "minimax"
MINIMAX_H3_CANVAS_MULTIPLE = 32
MOSS_IMAGE_CLIP_TYPE = "moss_image"
MOSS_IMAGE_CANVAS_MULTIPLE = 16
TILED_VAE_PIXEL_THRESHOLD = 4_200_000
MAX_REFERENCE_IMAGES = 4
MAX_LORAS_PER_REQUEST = 4
MIN_LORA_STRENGTH = -2.0
MAX_LORA_STRENGTH = 2.0

SUPPORTED_MEDIA_FAMILIES: frozenset[str] = frozenset(
    {"anima", "sdxl", "qwen_image", "minimax_h3_image", "moss_image"}
)
ALLOWED_COMFY_ASSET_SUBDIRS: frozenset[str] = frozenset(
    {"checkpoints", "diffusion_models", "text_encoders", "vae", "loras"}
)
BLACKWELL_ACCELERATORS: frozenset[str] = frozenset({"G4", "PRO6000", "RTXPRO6000"})

# Verified against Comfy-Org/ComfyUI@v0.49.0 (nodes.py + comfy_extras/nodes_minimax_h3.py)
COMFYUI_BASE_REQUIRED_NODES: frozenset[str] = frozenset(
    {
        "CheckpointLoaderSimple",
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "LoraLoader",
        "LoraLoaderModelOnly",
        "CLIPTextEncode",
        "TextEncodeQwenImageEdit",
        "EmptyLatentImage",
        "EmptySD3LatentImage",
        "EmptyFlux2LatentImage",
        "LoadImage",
        "ImageScale",
        "VAEEncode",
        "RepeatLatentBatch",
        "KSampler",
        "VAEDecode",
        "VAEDecodeTiled",
        "SaveImage",
    }
)
COMFYUI_FAMILY_REQUIRED_NODES: dict[str, frozenset[str]] = {
    "sdxl": frozenset(
        {
            "CheckpointLoaderSimple",
            "LoraLoader",
            "CLIPTextEncode",
            "EmptyLatentImage",
            "KSampler",
            "VAEDecode",
            "SaveImage",
        }
    ),
    "anima": frozenset(
        {
            "UNETLoader",
            "CLIPLoader",
            "VAELoader",
            "LoraLoaderModelOnly",
            "CLIPTextEncode",
            "EmptySD3LatentImage",
            "KSampler",
            "VAEDecode",
            "VAEDecodeTiled",
            "SaveImage",
        }
    ),
    "qwen_image": frozenset(
        {
            "UNETLoader",
            "CLIPLoader",
            "VAELoader",
            "LoraLoaderModelOnly",
            "CLIPTextEncode",
            "TextEncodeQwenImageEdit",
            "EmptySD3LatentImage",
            "KSampler",
            "VAEDecode",
            "VAEDecodeTiled",
            "SaveImage",
        }
    ),
    "minimax_h3_image": frozenset(
        {
            "UNETLoader",
            "CLIPLoader",
            "VAELoader",
            "LoraLoaderModelOnly",
            "MiniMaxH3ImageConditioning",
            "ConditioningZeroOut",
            "LoadImage",
            "RepeatLatentBatch",
            "KSampler",
            "VAEDecode",
            "VAEDecodeTiled",
            "SaveImage",
        }
    ),
    "moss_image": frozenset(
        {
            "UNETLoader",
            "CLIPLoader",
            "VAELoader",
            "LoraLoaderModelOnly",
            "CLIPTextEncode",
            "EmptyFlux2LatentImage",
            "KSampler",
            "VAEDecode",
            "VAEDecodeTiled",
            "SaveImage",
        }
    ),
}

MAX_UPLOAD_IMAGE_BYTES = 16 * 1024 * 1024
MAX_UPLOAD_IMAGE_DIM = 4096
MAX_UPLOAD_IMAGE_PIXELS = 4096 * 4096
MAX_OUTPUT_IMAGE_DIM = 6272
MAX_OUTPUT_IMAGE_PIXELS = 20_000_000


def synthesize_deterministic_png(
    width: int, height: int, *, prompt: str, seed: int
) -> bytes:
    """Create a valid, deterministic exact-dimension RGB PNG using pure stdlib (<5ms)."""
    w = max(1, min(int(width), MAX_UPLOAD_IMAGE_DIM))
    h = max(1, min(int(height), MAX_UPLOAD_IMAGE_DIM))
    digest = hashlib.sha256(f"{prompt}|{seed}".encode()).digest()
    r0, g0, b0 = digest[0], digest[1], digest[2]
    r1, g1, b1 = digest[3], digest[4], digest[5]

    # Build a single horizontal RGB gradient row once and reuse/shift vertically
    # so even 2048x2048 exact-size PNG synthesis stays instant in pure Python.
    base_row = bytearray(1 + w * 3)
    base_row[0] = 0  # PNG filter type 0 (None)
    denom_x = max(1, w - 1)
    for x in range(w):
        tx = x / denom_x
        off = 1 + x * 3
        base_row[off] = int(r0 * (1.0 - tx) + r1 * tx) & 0xFF
        base_row[off + 1] = int(g0 * (1.0 - tx) + g1 * tx) & 0xFF
        base_row[off + 2] = int(b0 * (1.0 - tx) + b1 * tx) & 0xFF
    band_rows: list[bytes] = []
    num_bands = 16
    for band in range(num_bands):
        shift = int((band / max(1, num_bands - 1)) * 40)
        br = bytearray(base_row)
        for i in range(1, len(br)):
            br[i] = (br[i] + shift) & 0xFF
        band_rows.append(bytes(br))

    rows = b"".join(band_rows[(y * num_bands) // h] for y in range(h))

    def _chunk(ctype: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(rows, level=1)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


def _validate_png_bytes(raw: bytes, *, max_dim: int, max_pixels: int) -> tuple[str, int, int]:
    """Verify complete PNG chunk structure, CRCs, non-animation, and bounded IDAT decode."""
    pos = 8
    n = len(raw)
    w = h = bit_depth = color_type = interlace = 0
    seen_ihdr = False
    seen_iend = False
    idat_parts: list[bytes] = []

    while pos + 12 <= n:
        chunk_len = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        data_start = pos + 8
        data_end = data_start + chunk_len
        if data_end + 4 > n:
            raise ValueError("Truncated PNG chunk")
        chunk_data = raw[data_start:data_end]
        expected_crc = struct.unpack(">I", raw[data_end : data_end + 4])[0]
        actual_crc = zlib.crc32(ctype + chunk_data) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError(f"Corrupted PNG chunk CRC in {ctype!r}")
        pos = data_end + 4

        if not seen_ihdr:
            if ctype != b"IHDR" or chunk_len != 13:
                raise ValueError("PNG must begin with a valid 13-byte IHDR chunk")
            w, h, bit_depth, color_type, comp, flt, interlace = struct.unpack(
                ">IIBBBBB", chunk_data
            )
            if not (1 <= w <= max_dim and 1 <= h <= max_dim):
                raise ValueError(f"PNG dimensions {w}x{h} exceed maximum {max_dim}px")
            if w * h > max_pixels:
                raise ValueError(f"PNG pixel count {w * h} exceeds maximum {max_pixels}")
            if comp != 0 or flt != 0 or interlace not in (0, 1):
                raise ValueError("Unsupported PNG compression/filter/interlace parameters")
            valid_depths = {
                0: {1, 2, 4, 8, 16},
                2: {8, 16},
                3: {1, 2, 4, 8},
                4: {8, 16},
                6: {8, 16},
            }
            if color_type not in valid_depths or bit_depth not in valid_depths[color_type]:
                raise ValueError("Unsupported PNG color type or bit depth")
            seen_ihdr = True
        elif ctype in (b"acTL", b"fcTL", b"fdAT"):
            raise ValueError("Animated PNG (APNG) multi-frame inputs are not supported")
        elif ctype == b"IDAT":
            idat_parts.append(chunk_data)
        elif ctype == b"IEND":
            if chunk_len != 0:
                raise ValueError("Malformed PNG IEND chunk")
            seen_iend = True
            break

    if not seen_ihdr or not seen_iend or not idat_parts:
        raise ValueError("Incomplete PNG image: missing IHDR, IDAT, or IEND")

    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color_type]
    bpp_bits = channels * bit_depth
    if interlace == 0:
        row_bytes = (w * bpp_bits + 7) // 8
        expected_raw = h * (1 + row_bytes)
    else:
        # Adam7 interlaced exact raw scanline byte count
        adam7 = (
            (0, 8, 0, 8),
            (4, 8, 0, 8),
            (0, 4, 4, 8),
            (2, 4, 0, 4),
            (0, 2, 2, 4),
            (1, 2, 0, 2),
            (0, 1, 1, 2),
        )
        expected_raw = 0
        for x0, dx, y0, dy in adam7:
            pw = (w - x0 + dx - 1) // dx if w > x0 else 0
            ph = (h - y0 + dy - 1) // dy if h > y0 else 0
            if pw > 0 and ph > 0:
                expected_raw += ph * (1 + (pw * bpp_bits + 7) // 8)
    max_decomp_bytes = min(expected_raw + 1, 128 * 1024 * 1024)
    try:
        decomp = zlib.decompressobj()
        raw_pixels = decomp.decompress(b"".join(idat_parts), max_decomp_bytes)
        if decomp.unconsumed_tail:
            raise ValueError("PNG decompressed image exceeds declared dimensions")
        raw_pixels += decomp.flush()
    except zlib.error as exc:
        raise ValueError(f"Corrupted PNG IDAT zlib stream: {exc}") from exc
    if len(raw_pixels) != expected_raw:
        raise ValueError(
            f"PNG pixel payload size mismatch ({len(raw_pixels)} != {expected_raw})"
        )
    if interlace == 0:
        stride = 1 + ((w * bpp_bits + 7) // 8)
        for row_idx in range(h):
            if raw_pixels[row_idx * stride] > 4:
                raise ValueError("Invalid PNG scanline filter byte")
    return "png", int(w), int(h)


def _validate_jpeg_bytes(raw: bytes, *, max_dim: int, max_pixels: int) -> tuple[str, int, int]:
    """Verify complete JPEG marker structure through SOS and EOI."""
    pos = 2
    n = len(raw)
    w = h = 0
    seen_sof = False
    seen_sos = False
    seen_eoi = False

    while pos < n:
        if seen_sos:
            # Inside entropy-coded scan: scan for non-stuffed marker 0xFF <non-0x00, non-RST>
            idx = raw.find(b"\xff", pos)
            if idx == -1 or idx + 1 >= n:
                break
            nxt = raw[idx + 1]
            if nxt == 0x00 or (0xD0 <= nxt <= 0xD7):
                pos = idx + 2
                continue
            if nxt == 0xFF:
                pos = idx + 1
                continue
            seen_sos = False
            pos = idx
            continue

        if raw[pos] != 0xFF:
            raise ValueError("Malformed JPEG stream: unexpected non-marker byte")
        while pos < n and raw[pos] == 0xFF:
            pos += 1
        if pos >= n:
            break
        marker = raw[pos]
        pos += 1
        if marker == 0xD9:  # EOI
            seen_eoi = True
            break
        if marker in (0xD8, 0x01) or (0xD0 <= marker <= 0xD7):
            continue
        if pos + 2 > n:
            raise ValueError("Truncated JPEG marker length")
        seg_len = struct.unpack(">H", raw[pos : pos + 2])[0]
        if seg_len < 2 or pos + seg_len > n:
            raise ValueError("Malformed or truncated JPEG segment")
        if marker in (0xC0, 0xC1, 0xC2):
            if seg_len < 8:
                raise ValueError("Malformed JPEG SOF header")
            precision = raw[pos + 2]
            h, w = struct.unpack(">HH", raw[pos + 3 : pos + 7])
            components = raw[pos + 7]
            if precision not in (8, 12) or components not in (1, 3, 4):
                raise ValueError("Unsupported JPEG precision or component count")
            if not (1 <= w <= max_dim and 1 <= h <= max_dim):
                raise ValueError(f"JPEG dimensions {w}x{h} exceed maximum {max_dim}px")
            if w * h > max_pixels:
                raise ValueError(f"JPEG pixel count {w * h} exceeds maximum {max_pixels}")
            seen_sof = True
        elif marker == 0xDA:  # SOS
            if not seen_sof:
                raise ValueError("Malformed JPEG: SOS appeared before SOF")
            seen_sos = True
        pos += seg_len

    if not seen_sof or not seen_eoi:
        raise ValueError("Incomplete JPEG image: missing SOF, scan data, or EOI")
    return "jpeg", int(w), int(h)


def _validate_webp_bytes(raw: bytes, *, max_dim: int, max_pixels: int) -> tuple[str, int, int]:
    """Verify complete RIFF/WebP container, rejecting animated multi-frame WebP."""
    if len(raw) < 30:
        raise ValueError("Truncated WebP image")
    riff_size = struct.unpack("<I", raw[4:8])[0]
    if 8 + riff_size > len(raw) or riff_size < 12:
        raise ValueError("Malformed or truncated WebP RIFF container")
    end = 8 + riff_size
    pos = 12
    w = h = 0
    seen_image_chunk = False
    while pos + 8 <= end:
        fourcc = raw[pos : pos + 4]
        clen = struct.unpack("<I", raw[pos + 4 : pos + 8])[0]
        cstart = pos + 8
        cend = cstart + clen
        if cend > end:
            raise ValueError("Truncated WebP chunk")
        if fourcc == b"VP8X":
            if clen < 10:
                raise ValueError("Malformed WebP VP8X chunk")
            flags = raw[cstart]
            if flags & 0x02:
                raise ValueError("Animated WebP multi-frame inputs are not supported")
            w = 1 + int.from_bytes(raw[cstart + 4 : cstart + 7], "little")
            h = 1 + int.from_bytes(raw[cstart + 7 : cstart + 10], "little")
        elif fourcc in (b"ANIM", b"ANMF"):
            raise ValueError("Animated WebP multi-frame inputs are not supported")
        elif fourcc == b"VP8L":
            if clen < 5 or raw[cstart] != 0x2F:
                raise ValueError("Malformed WebP VP8L bitstream")
            bits = int.from_bytes(raw[cstart + 1 : cstart + 5], "little")
            w = (bits & 0x3FFF) + 1
            h = ((bits >> 14) & 0x3FFF) + 1
            seen_image_chunk = True
        elif fourcc == b"VP8 ":
            if clen < 10 or raw[cstart + 3 : cstart + 6] != b"\x9d\x01\x2a":
                raise ValueError("Malformed WebP VP8 bitstream")
            w = struct.unpack("<H", raw[cstart + 6 : cstart + 8])[0] & 0x3FFF
            h = struct.unpack("<H", raw[cstart + 8 : cstart + 10])[0] & 0x3FFF
            seen_image_chunk = True
        pos = cend + (clen & 1)

    if not seen_image_chunk:
        raise ValueError("Incomplete WebP image: missing VP8/VP8L bitstream chunk")
    if not (1 <= w <= max_dim and 1 <= h <= max_dim):
        raise ValueError(f"WebP dimensions {w}x{h} exceed maximum {max_dim}px")
    if w * h > max_pixels:
        raise ValueError(f"WebP pixel count {w * h} exceeds maximum {max_pixels}")
    return "webp", int(w), int(h)


def validate_and_inspect_image_bytes(
    raw: bytes,
    *,
    max_bytes: int = MAX_UPLOAD_IMAGE_BYTES,
    max_dim: int = MAX_UPLOAD_IMAGE_DIM,
    max_pixels: int = MAX_UPLOAD_IMAGE_PIXELS,
) -> tuple[str, int, int]:
    """Validate complete single-frame PNG/JPEG/WebP structure and dimensions without Pillow."""
    if not raw:
        raise ValueError("Uploaded image payload is empty")
    if len(raw) > max_bytes:
        raise ValueError(f"Uploaded image exceeds maximum size ({max_bytes} bytes)")

    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return _validate_png_bytes(raw, max_dim=max_dim, max_pixels=max_pixels)
    if raw[:2] == b"\xff\xd8":
        return _validate_jpeg_bytes(raw, max_dim=max_dim, max_pixels=max_pixels)
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return _validate_webp_bytes(raw, max_dim=max_dim, max_pixels=max_pixels)

    raise ValueError("Unsupported image format; only PNG, JPEG, and WebP are allowed")


@dataclass(frozen=True, slots=True)
class ImageWeightAsset:
    """Single Hugging Face weight artifact required by a curated image preset."""

    repo_id: str
    repo_file: str
    subdir: str  # Relative to ComfyUI/models/
    filename: str
    size_gib: float
    shared: bool = False  # Shared encoders/VAE preserved during LRU checkpoint eviction
    sha256: str | None = None  # Optional verified LFS SHA-256 for cross-repo cache dedup


@dataclass(frozen=True, slots=True)
class ImagePresetSpec:
    """Curated or custom media generation preset shared by preflight, worker, and UI."""

    id: str
    display_name: str
    family: ImageFamily
    primary_repo_id: str
    supported_modes: tuple[ImageMode, ...]
    default_width: int
    default_height: int
    default_steps: int
    default_cfg: float
    default_sampler: str
    default_scheduler: str
    default_negative_prompt: str
    recommended_sizes: tuple[str, ...]
    weights_gib: float
    min_gpu_tier: str
    t4_risky: bool
    description: str
    assets: tuple[ImageWeightAsset, ...]
    media_kind: MediaKind = "image"
    source: PresetSource = "builtin"
    max_reference_images: int = 1
    blocked_accelerators: tuple[str, ...] = ()
    blackwell_assets: tuple[ImageWeightAsset, ...] = ()


_ANIMA_SHARED_ASSETS: tuple[ImageWeightAsset, ...] = (
    ImageWeightAsset(
        repo_id="circlestone-labs/Anima",
        repo_file="split_files/text_encoders/qwen_3_06b_base.safetensors",
        subdir="text_encoders",
        filename="qwen_3_06b_base.safetensors",
        size_gib=1.20,
        shared=True,
    ),
    ImageWeightAsset(
        repo_id="circlestone-labs/Anima",
        repo_file="split_files/vae/qwen_image_vae.safetensors",
        subdir="vae",
        filename="qwen_image_vae.safetensors",
        size_gib=0.25,
        shared=True,
    ),
)

_QWEN_IMAGE_SHARED_ASSETS: tuple[ImageWeightAsset, ...] = (
    ImageWeightAsset(
        repo_id="Qwen/Qwen-Image-2.1",
        repo_file="split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
        subdir="text_encoders",
        filename="qwen_2.5_vl_7b_fp8_scaled.safetensors",
        size_gib=7.60,
        shared=True,
    ),
    ImageWeightAsset(
        repo_id="Qwen/Qwen-Image-2.1",
        repo_file="split_files/vae/qwen_image_vae.safetensors",
        subdir="vae",
        filename="qwen_image_vae.safetensors",
        size_gib=0.25,
        shared=True,
    ),
)

# Verified LFS SHA-256 shared by Comfy-Org/Qwen3.5 and Comfy-Org/MOSS-Image
_QWEN35_9B_W4A8_GPTQ_SHA256 = (
    "4cc6a1543ad2061806da46f35f90cadb4801dcba246c44782cf42ec0feb6407c"
)

# Shared Qwen3-VL-32B text encoder aligns filenames with Comfy-Org/MiniMax-H3 (Phase 2 video)
# so image + video hot-swap on one warm GPU reuses the 15-25 GiB text encoder without re-download.
MINIMAX_H3_PROMPT_EXPANDER_ASSET = ImageWeightAsset(
    repo_id="Comfy-Org/Qwen3.5",
    repo_file="text_encoders/qwen3.5_9b_w4a8_gptq.safetensors",
    subdir="text_encoders",
    filename="qwen3.5_9b_w4a8_gptq.safetensors",
    size_gib=6.84,
    shared=True,
    sha256=_QWEN35_9B_W4A8_GPTQ_SHA256,
)


_MINIMAX_H3_IMAGE_SHARED_DEFAULT: tuple[ImageWeightAsset, ...] = (
    ImageWeightAsset(
        repo_id="Comfy-Org/MiniMax-H3-Image",
        repo_file="text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        subdir="text_encoders",
        filename="qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        size_gib=25.28,
        shared=True,
    ),
    ImageWeightAsset(
        repo_id="Comfy-Org/MiniMax-H3-Image",
        repo_file="vae/minimax_h3_image_vae_fp16.safetensors",
        subdir="vae",
        filename="minimax_h3_image_vae_fp16.safetensors",
        size_gib=1.09,
        shared=True,
    ),
)

_MINIMAX_H3_IMAGE_SHARED_BLACKWELL: tuple[ImageWeightAsset, ...] = (
    ImageWeightAsset(
        repo_id="Comfy-Org/MiniMax-H3-Image",
        repo_file="text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        subdir="text_encoders",
        filename="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        size_gib=14.61,
        shared=True,
    ),
    ImageWeightAsset(
        repo_id="Comfy-Org/MiniMax-H3-Image",
        repo_file="vae/minimax_h3_image_vae_fp16.safetensors",
        subdir="vae",
        filename="minimax_h3_image_vae_fp16.safetensors",
        size_gib=1.09,
        shared=True,
    ),
)

# Preserves Comfy-Org/MOSS-Image repo provenance while sharing verified content SHA-256
# with MINIMAX_H3_PROMPT_EXPANDER_ASSET for cross-repo remote cache deduplication.
_MOSS_IMAGE_SHARED_ASSETS: tuple[ImageWeightAsset, ...] = (
    ImageWeightAsset(
        repo_id="Comfy-Org/MOSS-Image",
        repo_file="text_encoders/qwen3.5_9b_w4a8_gptq.safetensors",
        subdir="text_encoders",
        filename="qwen3.5_9b_w4a8_gptq.safetensors",
        size_gib=6.84,
        shared=True,
        sha256=_QWEN35_9B_W4A8_GPTQ_SHA256,
    ),
    ImageWeightAsset(
        repo_id="Comfy-Org/MOSS-Image",
        repo_file="vae/flux2-vae_small.safetensors",
        subdir="vae",
        filename="flux2-vae_small.safetensors",
        size_gib=0.23,
        shared=True,
    ),
)

_DEFAULT_ANIME_NEGATIVE = (
    "worst quality, low quality, normal quality, bad anatomy, bad hands, extra digits, "
    "missing fingers, blurry, jpeg artifacts, watermark, signature, text"
)

_DEFAULT_MOSS_NEGATIVE = (
    "worst quality, low quality, bad anatomy, watermark, jpeg artifacts"
)

CURATED_IMAGE_PRESETS: tuple[ImagePresetSpec, ...] = (
    ImagePresetSpec(
        id="wai-anima",
        display_name="WAI-ANIMA v1.0",
        family="anima",
        primary_repo_id="diffusionmodels1254ani/waiANIMA",
        supported_modes=("txt2img", "img2img"),
        default_width=896,
        default_height=1152,
        default_steps=28,
        default_cfg=4.5,
        default_sampler="er_sde",
        default_scheduler="simple",
        default_negative_prompt=_DEFAULT_ANIME_NEGATIVE,
        recommended_sizes=("896x1152", "1024x1024", "1152x896", "832x1216"),
        weights_gib=5.60,
        min_gpu_tier="T4",
        t4_risky=False,
        description="Anime illustration flagship (Anima DiT); Danbooru tags + natural language.",
        assets=(
            *_ANIMA_SHARED_ASSETS,
            ImageWeightAsset(
                repo_id="diffusionmodels1254ani/waiANIMA",
                repo_file="waiANIMA_v10.safetensors",
                subdir="diffusion_models",
                filename="waiANIMA_v10.safetensors",
                size_gib=4.15,
                shared=False,
            ),
        ),
    ),
    ImagePresetSpec(
        id="anima-turbo",
        display_name="Anima Turbo v1.2b",
        family="anima",
        primary_repo_id="circlestone-labs/Anima",
        supported_modes=("txt2img", "img2img"),
        default_width=896,
        default_height=1152,
        default_steps=10,
        default_cfg=1.0,
        default_sampler="euler",
        default_scheduler="simple",
        default_negative_prompt="",
        recommended_sizes=("896x1152", "1024x1024", "1152x896"),
        weights_gib=5.60,
        min_gpu_tier="T4",
        t4_risky=False,
        description="Distilled fast Anima DiT (8-12 steps) for rapid prompt exploration.",
        assets=(
            *_ANIMA_SHARED_ASSETS,
            ImageWeightAsset(
                repo_id="circlestone-labs/Anima",
                repo_file="split_files/diffusion_models/anima-turbo-v1.2b.safetensors",
                subdir="diffusion_models",
                filename="anima-turbo-v1.2b.safetensors",
                size_gib=4.15,
                shared=False,
            ),
        ),
    ),
    ImagePresetSpec(
        id="wai-illustrious",
        display_name="WAI-Illustrious SDXL v17",
        family="sdxl",
        primary_repo_id="LyliaEngine/waiIllustriousSDXL_v170",
        supported_modes=("txt2img", "img2img"),
        default_width=896,
        default_height=1152,
        default_steps=25,
        default_cfg=6.0,
        default_sampler="euler_ancestral",
        default_scheduler="normal",
        default_negative_prompt=_DEFAULT_ANIME_NEGATIVE,
        recommended_sizes=("896x1152", "1024x1024", "1152x896", "832x1216"),
        weights_gib=6.60,
        min_gpu_tier="T4",
        t4_risky=False,
        description="Classic SDXL anime benchmark with deep character and style tag coverage.",
        assets=(
            ImageWeightAsset(
                repo_id="LyliaEngine/waiIllustriousSDXL_v170",
                repo_file="waiIllustriousSDXL_v170.safetensors",
                subdir="checkpoints",
                filename="waiIllustriousSDXL_v170.safetensors",
                size_gib=6.60,
                shared=False,
            ),
        ),
    ),
    ImagePresetSpec(
        id="qwen-image-2.1",
        display_name="Qwen-Image 2.1",
        family="qwen_image",
        primary_repo_id="Qwen/Qwen-Image-2.1",
        supported_modes=("txt2img", "img2img", "edit"),
        default_width=1024,
        default_height=1024,
        default_steps=20,
        default_cfg=4.0,
        default_sampler="euler",
        default_scheduler="simple",
        default_negative_prompt="",
        recommended_sizes=("1024x1024", "896x1152", "1152x896"),
        weights_gib=14.20,
        min_gpu_tier="L4",
        t4_risky=True,
        description=(
            "Unified bilingual T2I and instruction-based image editing DiT (L4/A100 recommended)."
        ),
        assets=(
            *_QWEN_IMAGE_SHARED_ASSETS,
            ImageWeightAsset(
                repo_id="Qwen/Qwen-Image-2.1",
                repo_file="split_files/diffusion_models/qwen_image_2.1_fp8.safetensors",
                subdir="diffusion_models",
                filename="qwen_image_2.1_fp8.safetensors",
                size_gib=6.35,
                shared=False,
            ),
        ),
    ),
    ImagePresetSpec(
        id="minimax-h3-image",
        display_name="MiniMax H3-Image",
        family="minimax_h3_image",
        primary_repo_id="Comfy-Org/MiniMax-H3-Image",
        supported_modes=("txt2img", "edit"),
        default_width=3104,
        default_height=3104,
        default_steps=6,
        default_cfg=1.0,
        default_sampler="euler",
        default_scheduler="simple",
        default_negative_prompt="",
        recommended_sizes=(
            "3104x3104",
            "4096x4096",
            "2048x2048",
            "3840x2176",
            "5472x3072",
            "2176x3840",
            "3456x2592",
            "2592x3456",
            "2688x1536",
        ),
        weights_gib=45.91,
        min_gpu_tier="L4",
        t4_risky=True,
        description=(
            "33B single-stream DiT (6-step distilled T2I & 1-4 ref edit; "
            "Blackwell G4 NVFP4 27.4 GiB / A100-H100-L4 INT8 45.9 GiB)."
        ),
        max_reference_images=MAX_REFERENCE_IMAGES,
        blocked_accelerators=("T4", "CPU", "MPS"),
        assets=(
            *_MINIMAX_H3_IMAGE_SHARED_DEFAULT,
            ImageWeightAsset(
                repo_id="Comfy-Org/MiniMax-H3-Image",
                repo_file="diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors",
                subdir="diffusion_models",
                filename="minimax_h3_image_pruned_int8_convrot.safetensors",
                size_gib=19.54,
                shared=False,
            ),
        ),
        blackwell_assets=(
            *_MINIMAX_H3_IMAGE_SHARED_BLACKWELL,
            ImageWeightAsset(
                repo_id="Comfy-Org/MiniMax-H3-Image",
                repo_file="diffusion_models/minimax_h3_image_pruned_nvfp4.safetensors",
                subdir="diffusion_models",
                filename="minimax_h3_image_pruned_nvfp4.safetensors",
                size_gib=11.68,
                shared=False,
            ),
        ),
    ),
    ImagePresetSpec(
        id="moss-image-sft",
        display_name="MOSS-Image SFT",
        family="moss_image",
        primary_repo_id="Comfy-Org/MOSS-Image",
        supported_modes=("txt2img", "img2img"),
        default_width=1024,
        default_height=1536,
        default_steps=25,
        default_cfg=2.5,
        default_sampler="er_sde",
        default_scheduler="simple",
        default_negative_prompt=_DEFAULT_MOSS_NEGATIVE,
        recommended_sizes=(
            "1024x1536",
            "1344x1792",
            "1536x2048",
            "1536x1536",
            "2048x2048",
            "1536x1024",
        ),
        weights_gib=12.11,
        min_gpu_tier="L4",
        t4_risky=True,
        description=(
            "OpenMOSS 5B DiT (Apache 2.0, native 1.5K-2K photorealistic portraits & "
            "natural skin texture; Qwen3.5-9B bilingual encoder, L4/A100/G4 recommended)."
        ),
        assets=(
            *_MOSS_IMAGE_SHARED_ASSETS,
            ImageWeightAsset(
                repo_id="Comfy-Org/MOSS-Image",
                repo_file="diffusion_models/moss_image_sft_int8_convrot.safetensors",
                subdir="diffusion_models",
                filename="moss_image_sft_int8_convrot.safetensors",
                size_gib=5.04,
                shared=False,
            ),
        ),
    ),
)

_PRESET_BY_ID: dict[str, ImagePresetSpec] = {p.id: p for p in CURATED_IMAGE_PRESETS}
_PRESET_BY_REPO: dict[str, ImagePresetSpec] = {}
for _p in CURATED_IMAGE_PRESETS:
    _PRESET_BY_REPO.setdefault(_p.primary_repo_id.lower(), _p)
_PRESET_BY_REPO.setdefault("minimaxai/minimax-h3-image", _PRESET_BY_ID["minimax-h3-image"])
_PRESET_BY_REPO.setdefault("openmoss-team/moss-image-sft", _PRESET_BY_ID["moss-image-sft"])


def is_blackwell_accelerator(accelerator: str | None) -> bool:
    """Return True when the accelerator supports native Blackwell NVFP4 kernels."""
    if not accelerator:
        return False
    return accelerator.strip().upper() in BLACKWELL_ACCELERATORS


def family_shared_assets(
    family: ImageFamily, *, accelerator: str | None = None
) -> tuple[ImageWeightAsset, ...]:
    """Return shared text_encoders/vae assets inherited by custom models of a family."""
    if family == "anima":
        return _ANIMA_SHARED_ASSETS
    if family == "qwen_image":
        return _QWEN_IMAGE_SHARED_ASSETS
    if family == "minimax_h3_image":
        if is_blackwell_accelerator(accelerator):
            return _MINIMAX_H3_IMAGE_SHARED_BLACKWELL
        return _MINIMAX_H3_IMAGE_SHARED_DEFAULT
    if family == "moss_image":
        return _MOSS_IMAGE_SHARED_ASSETS
    return ()


def resolve_preset_assets(
    preset: ImagePresetSpec, accelerator: str | None = None
) -> tuple[ImageWeightAsset, ...]:
    """Resolve hardware-adaptive weight assets for the active accelerator."""
    if preset.blackwell_assets and is_blackwell_accelerator(accelerator):
        return preset.blackwell_assets
    return preset.assets


def evaluate_preset_accelerator_fit(
    preset: ImagePresetSpec, accelerator: str | None
) -> tuple[AcceleratorFitStatus, str]:
    """Evaluate compatibility of a preset with a concrete accelerator tier."""
    if not accelerator:
        return "compatible", f"Requires {preset.min_gpu_tier}+ GPU."
    acc = accelerator.strip().upper()
    if acc in {b.upper() for b in preset.blocked_accelerators}:
        return (
            "incompatible",
            f"{preset.display_name} cannot run on {acc}; use G4, H100, A100, or L4 (High-RAM).",
        )
    if acc == "T4" and preset.t4_risky:
        return (
            "risky",
            f"{preset.display_name} exceeds comfortable T4 VRAM headroom; L4/A100/G4 recommended.",
        )
    if preset.family == "minimax_h3_image":
        resolved = resolve_preset_assets(preset, acc)
        total_gib = round(sum(a.size_gib for a in resolved), 1)
        if preset.source == "custom":
            if is_blackwell_accelerator(acc):
                return (
                    "recommended",
                    f"Custom H3 weights + NVFP4 shared encoder on {acc} (~{total_gib} GiB).",
                )
            if acc in ("H100", "H200", "A100"):
                return (
                    "recommended",
                    f"Custom H3 weights + INT8 shared encoder on {acc} "
                    f"(~{total_gib} GiB; High-RAM recommended).",
                )
            return (
                "risky",
                f"Custom H3 weights on {acc} (~{total_gib} GiB; requires High-RAM offload).",
            )
        if is_blackwell_accelerator(acc):
            return (
                "recommended",
                f"Native Blackwell NVFP4 on {acc} (~{total_gib} GiB weights, zero offload).",
            )
        if acc in ("H100", "H200", "A100"):
            return (
                "recommended",
                f"Uses pruned INT8 ConvRot on {acc} (~{total_gib} GiB; "
                "High-RAM recommended on 40G A100).",
            )
        return (
            "risky",
            f"Uses pruned INT8 ConvRot on {acc} (~{total_gib} GiB; "
            "requires High-RAM dynamic offload).",
        )
    if acc in ("G4", "H100", "H200", "A100", "L4"):
        return "recommended", f"Runs smoothly on {acc}."
    return "compatible", f"Compatible with {acc}."


def build_custom_model_preset(
    *,
    model_id: str,
    display_name: str,
    family: ImageFamily,
    repo_id: str,
    repo_file: str,
    filename: str,
    subdir: str | None = None,
    size_gib: float = 6.5,
    supported_modes: tuple[ImageMode, ...] | None = None,
    default_width: int | None = None,
    default_height: int | None = None,
    default_steps: int | None = None,
    default_cfg: float | None = None,
    default_sampler: str | None = None,
    default_scheduler: str | None = None,
    default_negative_prompt: str | None = None,
    min_gpu_tier: str | None = None,
    description: str = "",
) -> ImagePresetSpec:
    """Build a runtime ImagePresetSpec for a user-registered Hugging Face model."""
    resolved_subdir = subdir or ("checkpoints" if family == "sdxl" else "diffusion_models")
    primary_asset = ImageWeightAsset(
        repo_id=repo_id,
        repo_file=repo_file,
        subdir=resolved_subdir,
        filename=filename,
        size_gib=float(size_gib),
        shared=False,
    )
    default_shared = family_shared_assets(family, accelerator=None)
    blackwell_shared = family_shared_assets(family, accelerator="G4")
    default_assets = (*default_shared, primary_asset)
    bw_assets = (
        (*blackwell_shared, primary_asset) if blackwell_shared != default_shared else ()
    )
    total_gib = round(sum(a.size_gib for a in default_assets), 2)

    if family == "minimax_h3_image":
        modes: tuple[ImageMode, ...] = supported_modes or ("txt2img", "edit")
        w, h, s, c = default_width or 1536, default_height or 1536, default_steps or 6, (
            1.0 if default_cfg is None else default_cfg
        )
        sampler, sched = default_sampler or "euler", default_scheduler or "simple"
        neg = "" if default_negative_prompt is None else default_negative_prompt
        tier = min_gpu_tier or "L4"
        t4_risky = True
        blocked: tuple[str, ...] = ("T4", "CPU", "MPS")
        max_refs = MAX_REFERENCE_IMAGES
        rec_sizes = ("1536x1536", "2048x2048", "1792x1344", "1344x1792")
    elif family == "qwen_image":
        modes = supported_modes or ("txt2img", "img2img", "edit")
        w, h, s, c = default_width or 1024, default_height or 1024, default_steps or 20, (
            4.0 if default_cfg is None else default_cfg
        )
        sampler, sched = default_sampler or "euler", default_scheduler or "simple"
        neg = "" if default_negative_prompt is None else default_negative_prompt
        tier = min_gpu_tier or "L4"
        t4_risky = True
        blocked = ("CPU", "MPS")
        max_refs = 1
        rec_sizes = ("1024x1024", "896x1152", "1152x896")
    elif family == "moss_image":
        modes = supported_modes or ("txt2img", "img2img")
        w, h, s, c = default_width or 1024, default_height or 1536, default_steps or 25, (
            2.5 if default_cfg is None else default_cfg
        )
        sampler, sched = default_sampler or "er_sde", default_scheduler or "simple"
        neg = (
            _DEFAULT_MOSS_NEGATIVE
            if default_negative_prompt is None
            else default_negative_prompt
        )
        tier = min_gpu_tier or "L4"
        t4_risky = True
        blocked = ("CPU", "MPS")
        max_refs = 1
        rec_sizes = (
            "1024x1536",
            "1344x1792",
            "1536x2048",
            "1536x1536",
            "2048x2048",
            "1536x1024",
        )
    elif family == "anima":
        modes = supported_modes or ("txt2img", "img2img")
        w, h, s, c = default_width or 896, default_height or 1152, default_steps or 28, (
            4.5 if default_cfg is None else default_cfg
        )
        sampler, sched = default_sampler or "er_sde", default_scheduler or "simple"
        neg = (
            _DEFAULT_ANIME_NEGATIVE
            if default_negative_prompt is None
            else default_negative_prompt
        )
        tier = min_gpu_tier or "T4"
        t4_risky = False
        blocked = ("CPU", "MPS")
        max_refs = 1
        rec_sizes = ("896x1152", "1024x1024", "1152x896", "832x1216")
    else:  # sdxl
        modes = supported_modes or ("txt2img", "img2img")
        w, h, s, c = default_width or 896, default_height or 1152, default_steps or 25, (
            6.0 if default_cfg is None else default_cfg
        )
        sampler, sched = default_sampler or "euler_ancestral", default_scheduler or "normal"
        neg = (
            _DEFAULT_ANIME_NEGATIVE
            if default_negative_prompt is None
            else default_negative_prompt
        )
        tier = min_gpu_tier or "T4"
        t4_risky = False
        blocked = ("CPU", "MPS")
        max_refs = 1
        rec_sizes = ("896x1152", "1024x1024", "1152x896", "832x1216")

    return ImagePresetSpec(
        id=model_id,
        display_name=display_name,
        family=family,
        primary_repo_id=repo_id,
        supported_modes=modes,
        default_width=w,
        default_height=h,
        default_steps=s,
        default_cfg=c,
        default_sampler=sampler,
        default_scheduler=sched,
        default_negative_prompt=neg,
        recommended_sizes=rec_sizes,
        weights_gib=total_gib,
        min_gpu_tier=tier,
        t4_risky=t4_risky,
        description=description or f"Custom {family} model ({repo_id}).",
        assets=default_assets,
        media_kind="image",
        source="custom",
        max_reference_images=max_refs,
        blocked_accelerators=blocked,
        blackwell_assets=bw_assets,
    )


def list_image_presets() -> tuple[ImagePresetSpec, ...]:
    """Return all curated image presets in display order."""
    return CURATED_IMAGE_PRESETS


def get_image_preset(preset_id: str) -> ImagePresetSpec | None:
    """Resolve a curated preset by ID (case-insensitive) or primary HF repo ID."""
    key = preset_id.strip().lower()
    if key in _PRESET_BY_ID:
        return _PRESET_BY_ID[key]
    return _PRESET_BY_REPO.get(key)


def serialize_image_preset(
    preset: ImagePresetSpec, *, accelerator: str | None = None
) -> dict[str, Any]:
    """Serialize a preset into JSON-safe dict for API and remote worker config."""
    resolved_assets = resolve_preset_assets(preset, accelerator)
    resolved_gib = round(sum(a.size_gib for a in resolved_assets), 2)
    payload: dict[str, Any] = {
        "id": preset.id,
        "display_name": preset.display_name,
        "source": preset.source,
        "media_kind": preset.media_kind,
        "family": preset.family,
        "primary_repo_id": preset.primary_repo_id,
        "supported_modes": list(preset.supported_modes),
        "max_reference_images": preset.max_reference_images,
        "default_width": preset.default_width,
        "default_height": preset.default_height,
        "default_steps": preset.default_steps,
        "default_cfg": preset.default_cfg,
        "default_sampler": preset.default_sampler,
        "default_scheduler": preset.default_scheduler,
        "default_negative_prompt": preset.default_negative_prompt,
        "recommended_sizes": list(preset.recommended_sizes),
        "weights_gib": resolved_gib if resolved_assets else preset.weights_gib,
        "min_gpu_tier": preset.min_gpu_tier,
        "t4_risky": preset.t4_risky,
        "blocked_accelerators": list(preset.blocked_accelerators),
        "description": preset.description,
        "assets": [
            {
                "repo_id": a.repo_id,
                "repo_file": a.repo_file,
                "subdir": a.subdir,
                "filename": a.filename,
                "size_gib": a.size_gib,
                "shared": a.shared,
                **({"sha256": a.sha256} if a.sha256 else {}),
            }
            for a in resolved_assets
        ],
    }
    if accelerator:
        fit_status, fit_note = evaluate_preset_accelerator_fit(preset, accelerator)
        payload["accelerator_fit"] = fit_status
        payload["accelerator_fit_note"] = fit_note
    return payload


def _primary_asset(assets: tuple[ImageWeightAsset, ...]) -> ImageWeightAsset:
    for asset in assets:
        if not asset.shared:
            return asset
    return assets[-1]


def _asset_by_subdir(
    preset_id: str, assets: tuple[ImageWeightAsset, ...], subdir: str
) -> ImageWeightAsset:
    for asset in assets:
        if asset.subdir == subdir:
            return asset
    raise ValueError(f"Preset {preset_id!r} missing asset in subdir {subdir!r}")


def _align_multiple(val: int, multiple: int) -> int:
    return max(multiple, ((int(val) + multiple // 2) // multiple) * multiple)


def build_comfyui_api_workflow(
    preset_id: str,
    *,
    mode: ImageMode,
    prompt: str,
    negative_prompt: str | None = None,
    width: int | None = None,
    height: int | None = None,
    steps: int | None = None,
    cfg: float | None = None,
    seed: int = 42,
    batch_size: int = 1,
    denoise: float = 1.0,
    input_image_name: str | None = None,
    input_image_names: list[str] | tuple[str, ...] | None = None,
    loras: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
    filename_prefix: str = "gpuboats",
    preset: ImagePresetSpec | None = None,
    accelerator: str | None = None,
) -> dict[str, Any]:
    """Render a deterministic, curated ComfyUI `/prompt` API graph for a preset and mode."""
    spec = preset if preset is not None else get_image_preset(preset_id)
    if spec is None:
        raise ValueError(f"Unknown image preset: {preset_id!r}")
    if mode not in spec.supported_modes:
        raise ValueError(
            f"Preset {spec.id!r} does not support mode {mode!r} "
            f"(supported: {', '.join(spec.supported_modes)})"
        )
    ref_names: list[str] = []
    if input_image_names:
        ref_names = [n for n in input_image_names if n]
    elif input_image_name:
        ref_names = [input_image_name]

    if mode in ("img2img", "edit") and not ref_names:
        raise ValueError(f"Mode {mode!r} requires input_image_name")
    if len(ref_names) > spec.max_reference_images:
        raise ValueError(
            f"Preset {spec.id!r} supports at most {spec.max_reference_images} reference image(s), "
            f"got {len(ref_names)}"
        )

    lora_items: list[tuple[str, float]] = []
    if loras:
        if len(loras) > MAX_LORAS_PER_REQUEST:
            raise ValueError(f"At most {MAX_LORAS_PER_REQUEST} LoRAs are supported per request")
        for item in loras:
            fname = str(item.get("filename") or "").strip()
            if not fname:
                raise ValueError("LoRA entry missing filename")
            strength = float(item.get("strength", 1.0))
            if not (MIN_LORA_STRENGTH <= strength <= MAX_LORA_STRENGTH):
                raise ValueError(
                    f"LoRA strength must be between {MIN_LORA_STRENGTH} and {MAX_LORA_STRENGTH}"
                )
            lora_items.append((fname, strength))

    resolved_assets = resolve_preset_assets(spec, accelerator)
    w = width if width is not None else spec.default_width
    h = height if height is not None else spec.default_height
    s = steps if steps is not None else spec.default_steps
    c = cfg if cfg is not None else spec.default_cfg
    neg = spec.default_negative_prompt if negative_prompt is None else negative_prompt
    effective_denoise = 1.0 if mode == "txt2img" else max(0.1, min(1.0, float(denoise)))
    if mode == "edit" and denoise == 1.0:
        effective_denoise = 1.0

    if spec.family == "sdxl":
        ckpt = _primary_asset(resolved_assets).filename
        graph: dict[str, Any] = {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": ckpt},
            },
        }
        model_ref: list[Any] = ["1", 0]
        clip_ref: list[Any] = ["1", 1]
        for idx, (lora_file, strength) in enumerate(lora_items):
            lid = f"L{idx}"
            graph[lid] = {
                "class_type": "LoraLoader",
                "inputs": {
                    "model": model_ref,
                    "clip": clip_ref,
                    "lora_name": lora_file,
                    "strength_model": strength,
                    "strength_clip": strength,
                },
            }
            model_ref = [lid, 0]
            clip_ref = [lid, 1]

        graph["2"] = {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": prompt, "clip": clip_ref},
        }
        graph["3"] = {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": neg, "clip": clip_ref},
        }
        if mode == "txt2img":
            graph["4"] = {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": w, "height": h, "batch_size": batch_size},
            }
            latent_ref: list[Any] = ["4", 0]
        else:
            graph["10"] = {
                "class_type": "LoadImage",
                "inputs": {"image": ref_names[0]},
            }
            graph["12"] = {
                "class_type": "ImageScale",
                "inputs": {
                    "image": ["10", 0],
                    "upscale_method": "lanczos",
                    "width": w,
                    "height": h,
                    "crop": "center",
                },
            }
            graph["11"] = {
                "class_type": "VAEEncode",
                "inputs": {"pixels": ["12", 0], "vae": ["1", 2]},
            }
            graph["4"] = {
                "class_type": "RepeatLatentBatch",
                "inputs": {"samples": ["11", 0], "amount": batch_size},
            }
            latent_ref = ["4", 0]

        graph["5"] = {
            "class_type": "KSampler",
            "inputs": {
                "model": model_ref,
                "positive": ["2", 0],
                "negative": ["3", 0],
                "latent_image": latent_ref,
                "seed": int(seed),
                "steps": int(s),
                "cfg": float(c),
                "sampler_name": spec.default_sampler,
                "scheduler": spec.default_scheduler,
                "denoise": effective_denoise,
            },
        }
        graph["6"] = {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["5", 0], "vae": ["1", 2]},
        }
        graph["7"] = {
            "class_type": "SaveImage",
            "inputs": {"images": ["6", 0], "filename_prefix": filename_prefix},
        }
        return graph

    # Split-component DiT families: anima, qwen_image, minimax_h3_image, moss_image
    unet_file = _primary_asset(resolved_assets).filename
    clip_file = _asset_by_subdir(spec.id, resolved_assets, "text_encoders").filename
    vae_file = _asset_by_subdir(spec.id, resolved_assets, "vae").filename
    if spec.family == "minimax_h3_image":
        clip_type = MINIMAX_H3_CLIP_TYPE
    elif spec.family == "qwen_image":
        clip_type = "qwen_image"
    elif spec.family == "moss_image":
        clip_type = MOSS_IMAGE_CLIP_TYPE
    else:
        clip_type = "cosmos"

    graph = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_file, "weight_dtype": "default"},
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_file, "type": clip_type, "device": "default"},
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": vae_file},
        },
    }
    model_ref = ["1", 0]
    for idx, (lora_file, strength) in enumerate(lora_items):
        lid = f"L{idx}"
        graph[lid] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_ref,
                "lora_name": lora_file,
                "strength_model": strength,
            },
        }
        model_ref = [lid, 0]

    if spec.family == "minimax_h3_image":
        # Verified against Comfy-Org/ComfyUI@v0.49.0 comfy_extras/nodes_minimax_h3.py
        aligned_w = _align_multiple(w, MINIMAX_H3_CANVAS_MULTIPLE)
        aligned_h = _align_multiple(h, MINIMAX_H3_CANVAS_MULTIPLE)
        use_tiled_vae = (aligned_w * aligned_h) > TILED_VAE_PIXEL_THRESHOLD
        cond_inputs: dict[str, Any] = {
            "clip": ["2", 0],
            "vae": ["3", 0],
            "prompt": prompt,
            "width": aligned_w,
            "height": aligned_h,
        }
        if mode == "edit":
            for idx, rname in enumerate(ref_names, start=1):
                rid = f"R{idx}"
                graph[rid] = {
                    "class_type": "LoadImage",
                    "inputs": {"image": rname},
                }
                cond_inputs[f"images.image_{idx}"] = [rid, 0]
        graph["4"] = {
            "class_type": "MiniMaxH3ImageConditioning",
            "inputs": cond_inputs,
        }
        graph["5"] = {
            "class_type": "ConditioningZeroOut",
            "inputs": {"conditioning": ["4", 0]},
        }
        pos_ref: list[Any] = ["4", 0]
        neg_ref: list[Any] = ["5", 0]
        if batch_size > 1:
            graph["6"] = {
                "class_type": "RepeatLatentBatch",
                "inputs": {"samples": ["4", 1], "amount": int(batch_size)},
            }
            latent_ref = ["6", 0]
        else:
            latent_ref = ["4", 1]
    elif mode == "edit" and spec.family == "qwen_image":
        use_tiled_vae = (w * h) > TILED_VAE_PIXEL_THRESHOLD
        graph["10"] = {
            "class_type": "LoadImage",
            "inputs": {"image": ref_names[0]},
        }
        graph["12"] = {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["10", 0],
                "upscale_method": "lanczos",
                "width": w,
                "height": h,
                "crop": "center",
            },
        }
        graph["4"] = {
            "class_type": "TextEncodeQwenImageEdit",
            "inputs": {
                "prompt": prompt,
                "clip": ["2", 0],
                "vae": ["3", 0],
                "image": ["12", 0],
            },
        }
        graph["5"] = {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": neg, "clip": ["2", 0]},
        }
        graph["6"] = {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": w, "height": h, "batch_size": batch_size},
        }
        pos_ref = ["4", 0]
        neg_ref = ["5", 0]
        latent_ref = ["6", 0]
    else:
        lat_w = _align_multiple(w, MOSS_IMAGE_CANVAS_MULTIPLE) if spec.family == "moss_image" else w
        lat_h = _align_multiple(h, MOSS_IMAGE_CANVAS_MULTIPLE) if spec.family == "moss_image" else h
        use_tiled_vae = (lat_w * lat_h) > TILED_VAE_PIXEL_THRESHOLD
        graph["4"] = {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": prompt, "clip": ["2", 0]},
        }
        graph["5"] = {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": neg, "clip": ["2", 0]},
        }
        pos_ref = ["4", 0]
        neg_ref = ["5", 0]
        if mode == "txt2img":
            empty_node = (
                "EmptyFlux2LatentImage"
                if spec.family == "moss_image"
                else "EmptySD3LatentImage"
            )
            graph["6"] = {
                "class_type": empty_node,
                "inputs": {"width": lat_w, "height": lat_h, "batch_size": batch_size},
            }
            latent_ref = ["6", 0]
        else:
            graph["10"] = {
                "class_type": "LoadImage",
                "inputs": {"image": ref_names[0]},
            }
            graph["12"] = {
                "class_type": "ImageScale",
                "inputs": {
                    "image": ["10", 0],
                    "upscale_method": "lanczos",
                    "width": lat_w,
                    "height": lat_h,
                    "crop": "center",
                },
            }
            graph["11"] = {
                "class_type": "VAEEncode",
                "inputs": {"pixels": ["12", 0], "vae": ["3", 0]},
            }
            graph["6"] = {
                "class_type": "RepeatLatentBatch",
                "inputs": {"samples": ["11", 0], "amount": batch_size},
            }
            latent_ref = ["6", 0]

    graph["7"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "positive": pos_ref,
            "negative": neg_ref,
            "latent_image": latent_ref,
            "seed": int(seed),
            "steps": int(s),
            "cfg": float(c),
            "sampler_name": spec.default_sampler,
            "scheduler": spec.default_scheduler,
            "denoise": effective_denoise,
        },
    }
    if use_tiled_vae:
        graph["8"] = {
            "class_type": "VAEDecodeTiled",
            "inputs": {
                "samples": ["7", 0],
                "vae": ["3", 0],
                "tile_size": 1024,
                "overlap": 64,
                "temporal_size": 64,
                "temporal_overlap": 8,
            },
        }
    else:
        graph["8"] = {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["7", 0], "vae": ["3", 0]},
        }
    graph["9"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["8", 0], "filename_prefix": filename_prefix},
    }
    return graph

"""GGUF repository inspection, shard aggregation, and bounded binary header metadata parser."""

from __future__ import annotations

import logging
import re
import struct
from typing import Any, Literal
from urllib.parse import urljoin, urlparse

import httpx

from gpu_boats.models import AuxiliaryFileInfo, GgufVariantInfo

logger = logging.getLogger(__name__)

_HF_BASE = "https://huggingface.co"
_DEFAULT_HEADER_RANGE_BYTES = 65_536
_MAX_HEADER_BYTES = 131_072

# Standard llama.cpp GGUF shard pattern: e.g. Model-Q4_K_M-00001-of-00003.gguf
_SHARD_RE = re.compile(r"^(?P<prefix>.+)-(?P<idx>\d{4,5})-of-(?P<total>\d{4,5})\.gguf$", re.I)

# Ordered from most specific to least specific so Q4_K_M matches before Q4_0 / IQ2_XXS before IQ2
_QUANT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("IQ1_S", re.compile(r"(?:^|[-_./])iq1[_-]?s(?:$|[-_./])", re.I)),
    ("IQ1_M", re.compile(r"(?:^|[-_./])iq1[_-]?m(?:$|[-_./])", re.I)),
    ("IQ2_XXS", re.compile(r"(?:^|[-_./])iq2[_-]?xxs(?:$|[-_./])", re.I)),
    ("IQ2_XS", re.compile(r"(?:^|[-_./])iq2[_-]?xs(?:$|[-_./])", re.I)),
    ("IQ2_S", re.compile(r"(?:^|[-_./])iq2[_-]?s(?:$|[-_./])", re.I)),
    ("IQ2_M", re.compile(r"(?:^|[-_./])iq2[_-]?m(?:$|[-_./])", re.I)),
    ("IQ2", re.compile(r"(?:^|[-_./])iq2(?:$|[-_./])", re.I)),
    ("IQ3_XXS", re.compile(r"(?:^|[-_./])iq3[_-]?xxs(?:$|[-_./])", re.I)),
    ("IQ3_XS", re.compile(r"(?:^|[-_./])iq3[_-]?xs(?:$|[-_./])", re.I)),
    ("IQ3_S", re.compile(r"(?:^|[-_./])iq3[_-]?s(?:$|[-_./])", re.I)),
    ("IQ3_M", re.compile(r"(?:^|[-_./])iq3[_-]?m(?:$|[-_./])", re.I)),
    ("IQ3", re.compile(r"(?:^|[-_./])iq3(?:$|[-_./])", re.I)),
    ("IQ4_XS", re.compile(r"(?:^|[-_./])iq4[_-]?xs(?:$|[-_./])", re.I)),
    ("IQ4_NL", re.compile(r"(?:^|[-_./])iq4[_-]?nl(?:$|[-_./])", re.I)),
    ("IQ4", re.compile(r"(?:^|[-_./])iq4(?:$|[-_./])", re.I)),
    ("TQ1_0", re.compile(r"(?:^|[-_./])tq1[_-]?0(?:$|[-_./])", re.I)),
    ("TQ2_0", re.compile(r"(?:^|[-_./])tq2[_-]?0(?:$|[-_./])", re.I)),
    ("Q2_K_L", re.compile(r"(?:^|[-_./])q2[_-]?k[_-]?l(?:$|[-_./])", re.I)),
    ("Q2_K_S", re.compile(r"(?:^|[-_./])q2[_-]?k[_-]?s(?:$|[-_./])", re.I)),
    ("Q2_K", re.compile(r"(?:^|[-_./])q2[_-]?k(?:$|[-_./])", re.I)),
    ("Q3_K_XL", re.compile(r"(?:^|[-_./])q3[_-]?k[_-]?xl(?:$|[-_./])", re.I)),
    ("Q3_K_L", re.compile(r"(?:^|[-_./])q3[_-]?k[_-]?l(?:$|[-_./])", re.I)),
    ("Q3_K_M", re.compile(r"(?:^|[-_./])q3[_-]?k[_-]?m(?:$|[-_./])", re.I)),
    ("Q3_K_S", re.compile(r"(?:^|[-_./])q3[_-]?k[_-]?s(?:$|[-_./])", re.I)),
    ("Q3_K", re.compile(r"(?:^|[-_./])q3[_-]?k(?:$|[-_./])", re.I)),
    ("Q4_K_XL", re.compile(r"(?:^|[-_./])q4[_-]?k[_-]?xl(?:$|[-_./])", re.I)),
    ("Q4_K_L", re.compile(r"(?:^|[-_./])q4[_-]?k[_-]?l(?:$|[-_./])", re.I)),
    ("Q4_K_M", re.compile(r"(?:^|[-_./])q4[_-]?k[_-]?m(?:$|[-_./])", re.I)),
    ("Q4_K_S", re.compile(r"(?:^|[-_./])q4[_-]?k[_-]?s(?:$|[-_./])", re.I)),
    ("Q4_K", re.compile(r"(?:^|[-_./])q4[_-]?k(?:$|[-_./])", re.I)),
    ("Q4_1", re.compile(r"(?:^|[-_./])q4[_-]?1(?:$|[-_./])", re.I)),
    ("Q4_0", re.compile(r"(?:^|[-_./])q4[_-]?0(?:$|[-_./])", re.I)),
    ("Q5_K_XL", re.compile(r"(?:^|[-_./])q5[_-]?k[_-]?xl(?:$|[-_./])", re.I)),
    ("Q5_K_L", re.compile(r"(?:^|[-_./])q5[_-]?k[_-]?l(?:$|[-_./])", re.I)),
    ("Q5_K_M", re.compile(r"(?:^|[-_./])q5[_-]?k[_-]?m(?:$|[-_./])", re.I)),
    ("Q5_K_S", re.compile(r"(?:^|[-_./])q5[_-]?k[_-]?s(?:$|[-_./])", re.I)),
    ("Q5_K", re.compile(r"(?:^|[-_./])q5[_-]?k(?:$|[-_./])", re.I)),
    ("Q5_1", re.compile(r"(?:^|[-_./])q5[_-]?1(?:$|[-_./])", re.I)),
    ("Q5_0", re.compile(r"(?:^|[-_./])q5[_-]?0(?:$|[-_./])", re.I)),
    ("Q6_K_L", re.compile(r"(?:^|[-_./])q6[_-]?k[_-]?l(?:$|[-_./])", re.I)),
    ("Q6_K", re.compile(r"(?:^|[-_./])q6[_-]?k(?:$|[-_./])", re.I)),
    ("Q8_0", re.compile(r"(?:^|[-_./])q8[_-]?0(?:$|[-_./])", re.I)),
    ("MXFP4_MOE", re.compile(r"(?:^|[-_./])mxfp4[_-]?moe(?:$|[-_./])", re.I)),
    ("MXFP4", re.compile(r"(?:^|[-_./])mxfp4(?:$|[-_./])", re.I)),
    ("BF16", re.compile(r"(?:^|[-_./])bf16(?:$|[-_./])", re.I)),
    ("F16", re.compile(r"(?:^|[-_./])(?:f16|fp16)(?:$|[-_./])", re.I)),
    ("F32", re.compile(r"(?:^|[-_./])(?:f32|fp32)(?:$|[-_./])", re.I)),
)

# Relative quality ordering (higher = closer to lossless)
QUANT_QUALITY_RANK: dict[str, int] = {
    "TQ1_0": 10,
    "IQ1_S": 12,
    "IQ1_M": 15,
    "TQ2_0": 18,
    "IQ2_XXS": 20,
    "IQ2_XS": 22,
    "IQ2": 24,
    "IQ2_S": 25,
    "IQ2_M": 28,
    "Q2_K_S": 30,
    "Q2_K": 32,
    "Q2_K_L": 34,
    "IQ3_XXS": 36,
    "IQ3_XS": 38,
    "IQ3": 40,
    "IQ3_S": 42,
    "IQ3_M": 44,
    "Q3_K_S": 46,
    "Q3_K": 48,
    "Q3_K_M": 50,
    "Q3_K_L": 52,
    "Q3_K_XL": 54,
    "IQ4_XS": 58,
    "IQ4": 60,
    "IQ4_NL": 62,
    "MXFP4": 63,
    "MXFP4_MOE": 63,
    "Q4_0": 64,
    "Q4_1": 66,
    "Q4_K_S": 68,
    "Q4_K": 70,
    "Q4_K_M": 72,
    "Q4_K_L": 74,
    "Q4_K_XL": 75,
    "Q5_0": 78,
    "Q5_1": 79,
    "Q5_K_S": 80,
    "Q5_K": 82,
    "Q5_K_M": 84,
    "Q5_K_L": 86,
    "Q5_K_XL": 87,
    "Q6_K": 90,
    "Q6_K_L": 91,
    "Q8_0": 95,
    "F16": 98,
    "BF16": 98,
    "F32": 100,
}

KNOWN_LLAMACPP_LLM_ARCHS: frozenset[str] = frozenset(
    {
        "llama",
        "llama4",
        "qwen2",
        "qwen2moe",
        "qwen2vl",
        "qwen3",
        "qwen3moe",
        "qwen3next",
        "qwen35",
        "qwen35moe",
        "hunyuan-dense",
        "hunyuan-moe",
        "gemma",
        "gemma2",
        "gemma3",
        "gemma3n",
        "gemma4",
        "mistral",
        "mistral3",
        "mixtral",
        "phi2",
        "phi3",
        "phimoe",
        "deepseek",
        "deepseek2",
        "internlm2",
        "baichuan",
        "chatglm",
        "glm4",
        "glm4moe",
        "command-r",
        "cohere2",
        "starcoder",
        "starcoder2",
        "falcon",
        "gpt2",
        "gptj",
        "gptneox",
        "mpt",
        "olmo",
        "olmo2",
        "olmoe",
        "granite",
        "granitemoe",
        "smollm3",
        "minicpm",
        "minicpm3",
        "lfm2",
        "exaone",
        "exaone4",
        "nemotron",
        "bailingmoe",
        "seed_oss",
        "gpt-oss",
        "orion",
        "yi",
        "solar",
        "dbrx",
        "arctic",
        "jamba",
        "mamba",
        "mamba2",
        "rwkv6",
        "rwkv7",
        "bitnet",
    }
)

NON_LLM_GGUF_ARCHS: frozenset[str] = frozenset(
    {
        "clip",
        "flux",
        "sd3",
        "sdxl",
        "whisper",
        "wav2vec2",
        "hubert",
        "t5encoder",
        "bert",
        "nomic-bert",
        "jina-bert-v2",
        "roberta",
        "xlm-roberta",
    }
)

_GGUF_SCALAR_FMTS: dict[int, str] = {
    0: "<B",  # UINT8
    1: "<b",  # INT8
    2: "<H",  # UINT16
    3: "<h",  # INT16
    4: "<I",  # UINT32
    5: "<i",  # INT32
    6: "<f",  # FLOAT32
    7: "<?",  # BOOL
    10: "<Q",  # UINT64
    11: "<q",  # INT64
    12: "<d",  # FLOAT64
}

# GGUF general.file_type enum subset for fallback quant identification
_GGUF_FILE_TYPE_MAP: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    21: "Q2_K_S",
    22: "IQ3_XS",
    23: "IQ3_XXS",
    24: "IQ1_S",
    25: "IQ4_NL",
    26: "IQ3_S",
    27: "IQ3_M",
    28: "IQ2_S",
    29: "IQ2_M",
    30: "IQ4_XS",
    31: "IQ1_M",
    32: "BF16",
    36: "TQ1_0",
    37: "TQ2_0",
    38: "MXFP4_MOE",
}


def quant_quality_rank(quant_type: str) -> int:
    return QUANT_QUALITY_RANK.get(quant_type.strip().upper(), 55)


def extract_gguf_quant_type(filename: str) -> str:
    """Extract canonical GGUF quantization label (e.g. Q4_K_M, Q8_0, IQ2) from filename."""
    stem = filename.rsplit("/", 1)[-1]
    if stem.lower().endswith(".gguf"):
        stem = stem[:-5]
    # Strip shard suffix before matching
    stem = re.sub(r"-\d{4,5}-of-\d{4,5}$", "", stem, flags=re.I)
    for label, pat in _QUANT_PATTERNS:
        if pat.search(stem):
            return label
    # Try parent folder name as fallback (common in sharded repos: Q4_K_M/model-00001...)
    if "/" in filename:
        parent = filename.rsplit("/", 1)[0]
        for label, pat in _QUANT_PATTERNS:
            if pat.search(parent):
                return label
    return "UNKNOWN"


def classify_gguf_auxiliary(
    path: str,
) -> Literal["mmproj", "imatrix", "adapter", "auxiliary"] | None:
    """Return auxiliary classification if the GGUF file is NOT a primary LLM weight file."""
    low = path.lower()
    fname = low.rsplit("/", 1)[-1]
    if "mmproj" in fname or "projector" in fname or "vision_proj" in fname:
        return "mmproj"
    if "imatrix" in fname:
        return "imatrix"
    if "lora" in fname or "adapter" in fname:
        return "adapter"
    if (
        "vocab" in fname
        or "draft" in fname
        or "tokenizer" in fname
        or "/patch" in low
        or "-patch-" in fname
        or fname.startswith("patch")
        or "/mtp/" in low
        or fname.startswith("mtp-")
    ):
        return "auxiliary"
    return None


def group_gguf_repository_files(
    files: list[dict[str, Any]],
) -> tuple[list[GgufVariantInfo], list[AuxiliaryFileInfo]]:
    """Classify and group GGUF files from HF siblings/tree entries into primary variants & aux."""
    aux_files: list[AuxiliaryFileInfo] = []
    single_variants: list[GgufVariantInfo] = []
    shard_groups: dict[str, list[tuple[int, int, str, int, str | None]]] = {}

    for entry in files:
        raw_path = entry.get("rfilename") or entry.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            continue
        path = raw_path.strip()
        if not path.lower().endswith(".gguf"):
            continue
        lfs = entry.get("lfs")
        size_val = entry.get("size")
        if not isinstance(size_val, int) or size_val <= 0:
            if isinstance(lfs, dict) and isinstance(lfs.get("size"), int) and lfs["size"] > 0:
                size_val = int(lfs["size"])
            else:
                size_val = 0
        sha256: str | None = None
        if isinstance(lfs, dict):
            oid = lfs.get("oid") or lfs.get("sha256")
            if isinstance(oid, str) and len(oid) == 64:
                sha256 = oid.lower()

        aux_kind = classify_gguf_auxiliary(path)
        if aux_kind is not None:
            aux_files.append(AuxiliaryFileInfo(path=path, kind=aux_kind, size_bytes=size_val))
            continue

        m = _SHARD_RE.match(path)
        if m:
            prefix = m.group("prefix")
            idx = int(m.group("idx"))
            total = int(m.group("total"))
            if total >= 2 and 1 <= idx <= total:
                shard_groups.setdefault(prefix, []).append((idx, total, path, size_val, sha256))
                continue

        quant = extract_gguf_quant_type(path)
        single_variants.append(
            GgufVariantInfo(
                model_file=path,
                quant_type=quant,
                total_size_bytes=size_val,
                size_gb=round(size_val / (1024**3), 2) if size_val > 0 else 0.0,
                shard_count=1,
                shard_files=[path],
                shards_complete=True,
                missing_shards=[],
                missing_shard_count=0,
                sizes_complete=size_val > 0,
                shard_sizes={path: size_val} if size_val > 0 else {},
                shard_sha256s={path: sha256} if sha256 else {},
                sha256=sha256,
            )
        )

    _MAX_MISSING_SAMPLE = 16
    grouped_variants: list[GgufVariantInfo] = list(single_variants)
    for _prefix, items in shard_groups.items():
        items.sort(key=lambda x: x[0])
        declared_totals = {x[1] for x in items}
        expected_total = max(declared_totals)
        by_idx: dict[int, tuple[int, int, str, int, str | None]] = {}
        has_duplicate_idx = False
        for item in items:
            if item[0] in by_idx:
                has_duplicate_idx = True
            else:
                by_idx[item[0]] = item
        has_conflicting_totals = len(declared_totals) > 1
        # Bound allocation even for adversarial declared shard counts (e.g. 99999)
        missing_sample: list[int] = []
        if expected_total <= 256:
            missing_all = [i for i in range(1, expected_total + 1) if i not in by_idx]
            missing_count = len(missing_all)
            missing_sample = missing_all[:_MAX_MISSING_SAMPLE]
        else:
            missing_count = max(0, expected_total - len(by_idx))
            for i in range(1, expected_total + 1):
                if i not in by_idx:
                    missing_sample.append(i)
                    if len(missing_sample) >= _MAX_MISSING_SAMPLE:
                        break
        shard_paths = [x[2] for x in items]
        entry_path = by_idx[1][2] if 1 in by_idx else shard_paths[0]
        entry_sha = by_idx[1][4] if 1 in by_idx else items[0][4]
        sizes_complete = all(x[3] > 0 for x in items)
        total_bytes = sum(x[3] for x in items) if sizes_complete else 0
        shard_sizes = {x[2]: x[3] for x in items if x[3] > 0}
        shard_sha256s = {x[2]: x[4] for x in items if x[4]}
        quant = extract_gguf_quant_type(entry_path)
        shards_ok = (
            missing_count == 0
            and len(by_idx) == expected_total
            and not has_conflicting_totals
            and not has_duplicate_idx
        )
        note_parts: list[str] = []
        if has_conflicting_totals:
            note_parts.append(
                f"Conflicting shard totals declared: {sorted(declared_totals)}"
            )
        if has_duplicate_idx:
            note_parts.append("Duplicate shard indices detected")
        if not sizes_complete:
            note_parts.append("Incomplete shard size metadata")
        grouped_variants.append(
            GgufVariantInfo(
                model_file=entry_path,
                quant_type=quant,
                total_size_bytes=total_bytes,
                size_gb=round(total_bytes / (1024**3), 2) if total_bytes > 0 else 0.0,
                shard_count=expected_total,
                shard_files=shard_paths,
                shards_complete=shards_ok,
                missing_shards=missing_sample,
                missing_shard_count=missing_count,
                sizes_complete=sizes_complete,
                shard_sizes=shard_sizes,
                shard_sha256s=shard_sha256s,
                sha256=entry_sha,
                note="; ".join(note_parts) if note_parts else None,
            )
        )

    grouped_variants.sort(
        key=lambda v: (
            v.total_size_bytes if v.total_size_bytes > 0 else 10**18,
            quant_quality_rank(v.quant_type),
            v.model_file,
        )
    )
    aux_files.sort(key=lambda a: a.path)
    return grouped_variants, aux_files


def _is_allowed_hf_cdn_url(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme != "https":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    if port not in (None, 443):
        return False
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        return False
    return (
        host == "huggingface.co"
        or host.endswith(".hf.co")
        or host.endswith(".huggingface.co")
    )


def parse_gguf_header_bytes(buf: bytes) -> dict[str, Any]:
    """Parse bounded GGUF v2/v3 binary header KV pairs into architecture/KV metadata."""
    if len(buf) < 24 or buf[:4] != b"GGUF":
        return {}
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, 4)
    if version not in (2, 3) or n_kv > 65_536:
        return {}

    off = 24
    raw_kv: dict[str, Any] = {}

    def _read_str(offset: int) -> tuple[str, int]:
        if offset + 8 > len(buf):
            raise ValueError("truncated string len")
        slen = struct.unpack_from("<Q", buf, offset)[0]
        offset += 8
        if slen > 262_144 or offset + slen > len(buf):
            raise ValueError("truncated string body")
        return buf[offset : offset + slen].decode("utf-8", errors="replace"), offset + slen

    _CAPTURE_ARRAY_SUFFIXES = (
        ".ple.head_vocab_sizes",
        ".ple.layers",
        ".attention.recurrent_layers",
    )

    def _skip_val(
        offset: int, vtype: int, *, capture_scalar_array: bool = False
    ) -> tuple[Any, int]:
        fmt = _GGUF_SCALAR_FMTS.get(vtype)
        if fmt is not None:
            sz = struct.calcsize(fmt)
            if offset + sz > len(buf):
                raise ValueError("truncated scalar")
            return struct.unpack_from(fmt, buf, offset)[0], offset + sz
        if vtype == 8:
            return _read_str(offset)
        if vtype == 9:
            if offset + 12 > len(buf):
                raise ValueError("truncated array header")
            elem_type, count = struct.unpack_from("<IQ", buf, offset)
            offset += 12
            if count > 2_000_000:
                raise ValueError("array too large")
            elem_fmt = _GGUF_SCALAR_FMTS.get(elem_type)
            if elem_fmt is not None:
                elem_sz = struct.calcsize(elem_fmt)
                total_sz = count * elem_sz
                if offset + total_sz > len(buf):
                    raise ValueError("truncated scalar array")
                if capture_scalar_array and count <= 512:
                    vals = [
                        struct.unpack_from(elem_fmt, buf, offset + idx * elem_sz)[0]
                        for idx in range(count)
                    ]
                    return vals, offset + total_sz
                return None, offset + total_sz
            # Large string arrays (e.g. tokenizer.ggml.tokens) exceed 64 KiB header window
            for _ in range(count):
                _, offset = _skip_val(offset, elem_type)
            return None, offset
        raise ValueError(f"unknown gguf value type {vtype}")

    for _ in range(n_kv):
        if off + 12 > len(buf):
            break
        try:
            key, off = _read_str(off)
            if off + 4 > len(buf):
                break
            vtype = struct.unpack_from("<I", buf, off)[0]
            off += 4
            want_arr = vtype == 9 and key.lower().endswith(_CAPTURE_ARRAY_SUFFIXES)
            val, off = _skip_val(off, vtype, capture_scalar_array=want_arr)
            if val is not None and not key.startswith("tokenizer.ggml.tokens"):
                raw_kv[key] = val
        except ValueError:
            break

    meta: dict[str, Any] = {
        "gguf_version": int(version),
        "tensor_count": int(n_tensors),
    }
    arch = raw_kv.get("general.architecture")
    if isinstance(arch, str) and arch.strip():
        arch_clean = arch.strip().lower()
        meta["architecture"] = arch_clean
        prefix = f"{arch.strip()}."
        # Case-insensitive fallback lookup
        kv_low = {k.lower(): v for k, v in raw_kv.items()}
        p_low = f"{arch_clean}."

        def _int_field(suffix: str, lo: int, hi: int) -> int | None:
            v = raw_kv.get(prefix + suffix)
            if v is None:
                v = kv_low.get(p_low + suffix)
            if isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi:
                return int(v)
            return None

        layers = _int_field("block_count", 1, 512)
        if layers is not None:
            meta["num_hidden_layers"] = layers
        ctx = _int_field("context_length", 128, 4_194_304)
        if ctx is not None:
            meta["max_position_embeddings"] = ctx
        hidden = _int_field("embedding_length", 64, 65_536)
        if hidden is not None:
            meta["hidden_size"] = hidden
        heads = _int_field("attention.head_count", 1, 512)
        if heads is not None:
            meta["num_attention_heads"] = heads
        kv_heads = _int_field("attention.head_count_kv", 1, 512)
        if kv_heads is not None:
            meta["num_key_value_heads"] = kv_heads
        key_len = _int_field("attention.key_length", 16, 4096)
        val_len = _int_field("attention.value_length", 16, 4096)
        if key_len is not None:
            meta["head_dim"] = key_len
        elif hidden is not None and heads is not None and heads > 0:
            meta["head_dim"] = max(32, hidden // heads)
        if val_len is not None:
            meta["value_head_dim"] = val_len

        # Hybrid linear/full attention KV layer count (e.g. qwen4exp / qwen35 / jamba)
        rec_layers = raw_kv.get(prefix + "attention.recurrent_layers") or kv_low.get(
            p_low + "attention.recurrent_layers"
        )
        if isinstance(rec_layers, list) and 1 <= len(rec_layers) <= 512:
            if layers is None:
                layers = len(rec_layers)
                meta["num_hidden_layers"] = layers
            full_cnt = sum(1 for flag in rec_layers if not bool(flag))
            if full_cnt > 0:
                meta["kv_cache_layers"] = full_cnt
        full_attn_iv = _int_field("full_attention_interval", 1, 64)
        if full_attn_iv is not None:
            meta["full_attention_interval"] = full_attn_iv
            if "kv_cache_layers" not in meta and layers is not None and full_attn_iv > 1:
                meta["kv_cache_layers"] = max(1, layers // full_attn_iv)

        # Host-RAM-resident Per-Layer Embedding (PLE / Engram n-gram) table parameter count
        ple_vocabs = raw_kv.get(prefix + "ple.head_vocab_sizes") or kv_low.get(
            p_low + "ple.head_vocab_sizes"
        )
        ple_dim = _int_field("embedding_length_per_layer_input", 1, 16_384)
        ple_layers = raw_kv.get(prefix + "ple.layers") or kv_low.get(p_low + "ple.layers")
        if (
            isinstance(ple_vocabs, list)
            and ple_vocabs
            and all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in ple_vocabs)
            and ple_dim is not None
        ):
            ple_layer_cnt = (
                len(ple_layers) if isinstance(ple_layers, list) and len(ple_layers) > 0 else 1
            )
            meta["ple_table_params"] = int(sum(ple_vocabs)) * int(ple_dim) * int(ple_layer_cnt)

    gtype = raw_kv.get("general.type")
    if isinstance(gtype, str) and gtype.strip():
        meta["general_type"] = gtype.strip().lower()

    ftype = raw_kv.get("general.file_type")
    if isinstance(ftype, int) and not isinstance(ftype, bool):
        meta["file_type"] = int(ftype)
        if int(ftype) in _GGUF_FILE_TYPE_MAP:
            meta["header_quant_type"] = _GGUF_FILE_TYPE_MAP[int(ftype)]

    if isinstance(raw_kv.get("tokenizer.chat_template"), str) and raw_kv["tokenizer.chat_template"]:
        meta["has_chat_template"] = True
    if isinstance(raw_kv.get("tokenizer.ggml.model"), str):
        meta["tokenizer_model"] = str(raw_kv["tokenizer.ggml.model"])
    split_cnt = raw_kv.get("split.count")
    if isinstance(split_cnt, int) and split_cnt >= 1:
        meta["split_count"] = int(split_cnt)
    return meta


async def fetch_gguf_header_metadata(
    model_id: str,
    model_file: str,
    *,
    revision: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    timeout_seconds: float = 4.5,
    range_bytes: int = _DEFAULT_HEADER_RANGE_BYTES,
) -> dict[str, Any]:
    """Fetch bounded first 64 KiB of a GGUF file from HF Hub / official *.hf.co CDN."""
    rev = (revision or "main").strip()
    start_url = f"{_HF_BASE}/{model_id}/resolve/{rev}/{model_file}"
    max_read = min(max(4096, range_bytes), _MAX_HEADER_BYTES)

    async with httpx.AsyncClient(
        verify=True,
        timeout=timeout_seconds,
        follow_redirects=False,
        transport=transport,
    ) as client:
        current = start_url
        for _ in range(6):
            if not _is_allowed_hf_cdn_url(current):
                logger.warning("Blocked GGUF Range redirect to disallowed host: %s", current)
                return {}
            try:
                async with client.stream(
                    "GET",
                    current,
                    headers={"Range": f"bytes=0-{max_read - 1}"},
                ) as resp:
                    status = resp.status_code
                    if status in (301, 302, 303, 307, 308):
                        loc = resp.headers.get("location")
                        if not loc:
                            return {}
                        current = urljoin(current, loc)
                        continue
                    if status not in (200, 206):
                        return {}
                    buf = bytearray()
                    async for chunk in resp.aiter_bytes(chunk_size=16_384):
                        buf.extend(chunk)
                        if len(buf) >= max_read:
                            break
                    return parse_gguf_header_bytes(bytes(buf[:max_read]))
            except Exception as exc:
                logger.debug(
                    "GGUF header Range probe failed for %s/%s: %s", model_id, model_file, exc
                )
                return {}
    return {}

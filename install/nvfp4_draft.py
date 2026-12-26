"""A draft checkpoint NVIDIA ModelOpt released in NVFP4 (W4A16_NVFP4, as
nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark), converted into
the BF16 checkpoint the engine loads: config.json without its
quantization_config, and model.safetensors.

Each quantized weight is a U8 tensor of two E2M1 values a byte, low nibble
first, its weight_scale one E4M3 scale per 16 values and its weight_scale_2
one F32 scale for the tensor; it is dequantized to float32 and rounded to
BF16. The other tensors, BF16, are copied as they are. The conversion is
deterministic, so a reinstallation derives the same bytes
(assembly.derived_draft)."""

import json
import math
import struct

import numpy as np

from . import dflash_gguf
from .dflash_gguf import UE4M3, _to_bf16
from .models import ModelError

GROUP = 16
# ggml's doubled E2M1 values, but code 8 is -0, as ModelOpt's is: the BF16
# checkpoint keeps the sign of each zero.
E2M1 = dflash_gguf.E2M1.copy()
E2M1[8] = -0.0
WIDTHS = {"BF16": 2, "F32": 4, "U8": 1, "F8_E4M3": 1}


def is_nvfp4(config):
    """Whether a draft's configuration states ModelOpt's NVFP4 weights."""
    quantization = config.get("quantization_config")
    return (
        isinstance(quantization, dict)
        and quantization.get("quant_method") == "modelopt"
        and quantization.get("quant_algo") == "W4A16_NVFP4"
    )


def config_bytes(config):
    """The converted checkpoint's configuration: config, read from the
    release, without its quantization_config."""
    if not is_nvfp4(config):
        raise ModelError("the draft is not a ModelOpt W4A16_NVFP4 checkpoint")
    group = config["quantization_config"].get("group_size")
    if group != GROUP:
        raise ModelError(f"NVFP4 draft groups of {group} values; only {GROUP} convert")
    converted = {k: v for k, v in config.items() if k != "quantization_config"}
    return json.dumps(converted, indent=2, sort_keys=True).encode()


def _unique(pairs):
    """A JSON object of pairs, refused where a key repeats."""
    if len({key for key, _ in pairs}) != len(pairs):
        raise ValueError("repeated key")
    return dict(pairs)


def _whole(value):
    return type(value) is int and value >= 0


def _header(path):
    """The safetensors header of path: tensors of whole-number shapes and
    offsets, each of its dtype's size, lying in its data without overlapping
    another, so that the converted tensor data is at most four times the
    release's."""
    invalid = "invalid NVFP4 draft safetensors header"
    with open(path, "rb") as file:
        prefix = file.read(8)
        size = int.from_bytes(prefix, "little")
        if len(prefix) != 8 or not 2 <= size <= 100_000_000:
            raise ModelError(invalid)
        text = file.read(size)
        try:
            header = json.loads(text, object_pairs_hook=_unique)
        except (ValueError, RecursionError) as error:
            raise ModelError(invalid) from error
        data = file.seek(0, 2) - 8 - size
    if len(text) != size or not isinstance(header, dict):
        raise ModelError(invalid)
    header.pop("__metadata__", None)
    if not header:
        raise ModelError("the NVFP4 draft holds no tensors")
    spans = []
    for name, entry in header.items():
        entry = entry if isinstance(entry, dict) else {}
        offsets, shape = entry.get("data_offsets"), entry.get("shape")
        if not (
            isinstance(entry.get("dtype"), str)
            and entry["dtype"] in WIDTHS
            and isinstance(offsets, list)
            and len(offsets) == 2
            and all(map(_whole, offsets))
            and isinstance(shape, list)
            and all(map(_whole, shape))
        ):
            raise ModelError(f"NVFP4 draft tensor {name} is not one Splash converts")
        begin, end = offsets
        if end > data or end - begin != math.prod(shape) * WIDTHS[entry["dtype"]]:
            raise ModelError(f"NVFP4 draft tensor {name} lies outside its data")
        spans.append((begin, end))
    spans.sort()
    if any(after[0] < before[1] for before, after in zip(spans, spans[1:])):
        raise ModelError("NVFP4 draft tensors overlap")
    return 8 + size, header


def write_checkpoint(config, weights, stage):
    """Write the NVFP4 draft of config (its config.json, read) and weights
    (its one model.safetensors) into stage as config.json and BF16
    model.safetensors, one tensor at a time."""
    (stage / "config.json").write_bytes(config_bytes(config))
    base, header = _header(weights)
    scales = {n for n in header if n.endswith((".weight_scale", ".weight_scale_2"))}
    names = sorted(set(header) - scales)
    quantized = [n for n in names if header[n]["dtype"] == "U8"]
    if scales != {n + s for n in quantized for s in ("_scale", "_scale_2")}:
        raise ModelError("the NVFP4 draft's scales are not its quantized tensors'")

    def read(name, dtype=np.uint8):
        begin, end = header[name]["data_offsets"]
        raw = np.fromfile(weights, np.uint8, end - begin, offset=base + begin)
        if raw.size != end - begin:
            raise ModelError("the draft changed while converting it")
        return raw.view(dtype)

    def shape(name):
        """The BF16 shape of name, a BF16 tensor or a U8 one with its scales."""
        entry = header[name]
        if entry["dtype"] == "BF16":
            return entry["shape"]
        if entry["dtype"] != "U8" or len(entry["shape"]) != 2:
            raise ModelError(f"NVFP4 draft tensor {name} is not one Splash converts")
        rows, half = entry["shape"]
        if not rows or not half or half * 2 % GROUP:
            raise ModelError(f"NVFP4 draft tensor {name} is not whole groups")
        scale, outer = header[name + "_scale"], header[name + "_scale_2"]
        if (
            scale["dtype"] != "F8_E4M3"
            or scale["shape"] != [rows, half * 2 // GROUP]
            or outer["dtype"] != "F32"
            or outer["shape"] not in ([], [1])
        ):
            raise ModelError(f"NVFP4 draft tensor {name} lacks its scales")
        return [rows, half * 2]

    def load(name):
        if header[name]["dtype"] == "BF16":
            return read(name)
        rows, half = header[name]["shape"]
        outer = read(name + "_scale_2", np.float32)[0]
        if not np.isfinite(outer) or outer <= 0:
            raise ModelError(
                f"NVFP4 draft tensor {name}'s weight_scale_2 is not finite and positive"
            )
        packed = read(name).reshape(rows, half)
        blocks = read(name + "_scale")
        # ModelOpt's block scales are nonnegative and finite: no sign bit, and
        # never E4M3's NaN, which UE4M3 (ggml's table) reads as zero.
        if (blocks >= 0x7F).any():
            raise ModelError(f"NVFP4 draft tensor {name} has a negative or NaN scale")
        # Two values a byte, low nibble first; UE4M3 halves each scale as
        # E2M1 doubles each value.
        nibbles = np.stack([packed & 0x0F, packed >> 4], axis=-1)
        values = E2M1[nibbles.reshape(rows, -1, GROUP)] * UE4M3[blocks].reshape(
            rows, -1, 1
        )
        # An overflow is refused below, not warned of.
        with np.errstate(over="ignore"):
            words = _to_bf16(values.reshape(rows, -1) * outer)
        if ((words & 0x7F80) == 0x7F80).any():
            raise ModelError(f"NVFP4 draft tensor {name} overflows BF16")
        return words

    table, offset = {}, 0
    for name in names:
        dims = shape(name)
        size = 2 * math.prod(dims)
        table[name] = {
            "dtype": "BF16",
            "shape": dims,
            "data_offsets": [offset, offset + size],
        }
        offset += size
    encoded = json.dumps(table).encode()
    encoded += b" " * (-len(encoded) % 8)
    with open(stage / "model.safetensors", "wb") as file:
        file.write(struct.pack("<Q", len(encoded)) + encoded)
        for name in names:
            data = load(name)
            begin, end = table[name]["data_offsets"]
            if data.nbytes != end - begin:
                raise ModelError(f"NVFP4 draft tensor {name} has an unexpected shape")
            file.write(data)

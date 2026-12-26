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
    group = config["quantization_config"].get("group_size")
    if group != GROUP:
        raise ModelError(f"NVFP4 draft groups of {group} values; only {GROUP} convert")
    converted = {k: v for k, v in config.items() if k != "quantization_config"}
    return json.dumps(converted, indent=2, sort_keys=True).encode()


def _header(path):
    """The safetensors header of path, every tensor of which lies in its
    data, of its dtype's size."""
    with open(path, "rb") as file:
        prefix = file.read(8)
        size = int.from_bytes(prefix, "little")
        if len(prefix) != 8 or not 2 <= size <= 100_000_000:
            raise ModelError("invalid NVFP4 draft safetensors header")
        try:
            header = json.loads(file.read(size))
        except (ValueError, RecursionError) as error:
            raise ModelError("invalid NVFP4 draft safetensors header") from error
        data = file.seek(0, 2) - 8 - size
    if not isinstance(header, dict):
        raise ModelError("invalid NVFP4 draft safetensors header")
    header.pop("__metadata__", None)
    for name, entry in header.items():
        try:
            begin, end = entry["data_offsets"]
            shape = [int(d) for d in entry["shape"]]
            count = int(np.prod(shape, dtype=np.int64))
            width = WIDTHS[entry["dtype"]]
        except (KeyError, TypeError, ValueError) as error:
            raise ModelError(
                f"NVFP4 draft tensor {name} is not one Splash converts"
            ) from error
        if not 0 <= begin <= end <= data or end - begin != count * width:
            raise ModelError(f"NVFP4 draft tensor {name} lies outside its data")
    return 8 + size, header


def write_checkpoint(config, weights, stage):
    """Write the NVFP4 draft of config (its config.json, read) and weights
    (its one model.safetensors) into stage as config.json and BF16
    model.safetensors, one tensor at a time."""
    (stage / "config.json").write_bytes(config_bytes(config))
    base, header = _header(weights)
    scales = {n for n in header if n.endswith((".weight_scale", ".weight_scale_2"))}
    names = sorted(set(header) - scales)

    def read(name, dtype=np.uint8):
        begin, end = header[name]["data_offsets"]
        return np.fromfile(weights, np.uint8, end - begin, offset=base + begin).view(
            dtype
        )

    def shape(name):
        """The BF16 shape of name, a BF16 tensor or a U8 one with its scales."""
        entry = header[name]
        if entry["dtype"] == "BF16":
            return entry["shape"]
        if entry["dtype"] != "U8" or len(entry["shape"]) != 2:
            raise ModelError(f"NVFP4 draft tensor {name} is not one Splash converts")
        rows, half = entry["shape"]
        scale, outer = header.get(name + "_scale"), header.get(name + "_scale_2")
        if (
            not scale
            or not outer
            or scale["dtype"] != "F8_E4M3"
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
        packed = read(name).reshape(rows, half)
        blocks = read(name + "_scale")
        # ModelOpt's block scales are positive and finite: no sign bit, and
        # never E4M3's NaN, which UE4M3 (ggml's table) reads as zero.
        if (blocks >= 0x7F).any():
            raise ModelError(f"NVFP4 draft tensor {name} has a negative or NaN scale")
        # Two values a byte, low nibble first; UE4M3 halves each scale as
        # E2M1 doubles each value.
        nibbles = np.stack([packed & 0x0F, packed >> 4], axis=-1)
        values = E2M1[nibbles.reshape(rows, -1, GROUP)] * UE4M3[blocks].reshape(
            rows, -1, 1
        )
        outer = read(name + "_scale_2", np.float32)[0]
        return _to_bf16(values.reshape(rows, -1) * outer)

    table, offset = {}, 0
    for name in names:
        dims = shape(name)
        size = 2 * int(np.prod(dims, dtype=np.int64))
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

"""A draft released in ModelOpt NVFP4 converted into a BF16 checkpoint:
its weights dequantized from E2M1 values, E4M3 group scales and an F32
tensor scale, its configuration without quantization_config, the release's
files linked under draft/nvfp4/ once the engine accepts the converted
configuration, and the checkpoint an installation derives from them once
(assembly.derived_draft). The checkpoints are small synthetic ones laid out
like nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark's."""

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dev.tests.install.test_dflash_gguf import bf16, read_safetensors
from dev.tests.installer_fixtures import (
    CONFIGS,
    LIGHTNING,
    fixture,
    tensor_table,
    write_target,
)
from install import assembly, hub, models, nvfp4_draft, upstream

QUANTIZATION = {
    "quant_method": "modelopt",
    "quant_algo": "W4A16_NVFP4",
    "group_size": 16,
    "exclude_modules": ["*embed_tokens*", "*markov_w1*", "*self_attn*"],
}
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def e4m3(byte):
    exponent, mantissa = byte >> 3, byte & 7
    if exponent == 0:
        return mantissa * 2.0**-9
    return (1 + mantissa / 8) * 2.0 ** (exponent - 7)


def write_safetensors(path, tensors):
    """tensors: name -> (dtype, shape, bytes)."""
    table, offset = {}, 0
    for name, (dtype, shape, raw) in tensors.items():
        table[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
    encoded = json.dumps(table).encode()
    path.write_bytes(
        struct.pack("<Q", len(encoded))
        + encoded
        + b"".join(t[2] for t in tensors.values())
    )
    return path


def release(directory, *, scale=None, outer=0.75, quantization=QUANTIZATION, edit=dict):
    """An NVFP4 draft: fc.weight U8 [2, 16] (two rows of two 16-value groups),
    its scales and a BF16 norm, its tensors as edit returns them; and the
    values fc dequantizes to."""
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 16, (2, 32))
    codes[0, :2] = 8, 0  # -0 and +0
    scales = (
        rng.integers(0x30, 0x48, (2, 2)) if scale is None else np.full((2, 2), scale)
    )
    packed = (codes[:, 0::2] | codes[:, 1::2] << 4).astype(np.uint8)
    signed = [(-1 if c & 8 else 1) * E2M1[c & 7] for c in codes.reshape(-1)]
    groups = np.repeat([[e4m3(int(s)) for s in row] for row in scales], 16, axis=1)
    expected = np.array(signed).reshape(2, 32) * groups * 0.75
    norm = rng.standard_normal(32).astype(np.float32)
    directory.mkdir(exist_ok=True)
    tensors = {
        "fc.weight": ("U8", [2, 16], packed.tobytes()),
        "fc.weight_scale": ("F8_E4M3", [2, 2], scales.astype(np.uint8).tobytes()),
        "fc.weight_scale_2": ("F32", [], struct.pack("<f", outer)),
        "hidden_norm.weight": ("BF16", [32], bf16(norm).tobytes()),
    }
    write_safetensors(directory / "model.safetensors", edit(tensors))
    config = json.loads(
        (CONFIGS / "nemotron-3.5-lightning/dspark-draft-config.json").read_text()
    )
    (directory / "config.json").write_text(
        json.dumps(config | {"quantization_config": quantization})
    )
    return expected, norm


class ConversionTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def convert(self, source, name="stage"):
        stage = self.root / name
        stage.mkdir()
        config = json.loads((source / "config.json").read_text())
        nvfp4_draft.write_checkpoint(config, source / "model.safetensors", stage)
        return stage

    def test_dequantizes_and_drops_the_quantization(self):
        source = self.root / "release"
        expected, norm = release(source)
        stage = self.convert(source)
        config = json.loads((stage / "config.json").read_text())
        self.assertNotIn("quantization_config", config)
        self.assertEqual(config["architectures"], ["Qwen3DSparkModel"])
        tensors = read_safetensors(stage / "model.safetensors")
        self.assertEqual(set(tensors), {"fc.weight", "hidden_norm.weight"})
        # Word for word, so that -0 stays -0.
        np.testing.assert_array_equal(bf16(tensors["fc.weight"]), bf16(expected))
        self.assertEqual(bf16(tensors["fc.weight"])[0, :2].tolist(), [0x8000, 0])
        np.testing.assert_array_equal(
            tensors["hidden_norm.weight"],
            (bf16(norm).astype(np.uint32) << 16).view(np.float32),
        )
        again = self.convert(source, "again")
        for name in ("config.json", "model.safetensors"):
            self.assertEqual((stage / name).read_bytes(), (again / name).read_bytes())

    def test_other_checkpoints_are_refused(self):
        for options, refusal in (
            ({"quantization": QUANTIZATION | {"group_size": 32}}, "groups of 32"),
            ({"scale": 0xB8}, "negative or NaN scale"),
            ({"scale": 0x7F}, "negative or NaN scale"),
            ({"outer": float("nan")}, "negative or NaN scale"),
            ({"outer": float("inf")}, "negative or NaN scale"),
            ({"outer": -0.75}, "negative or NaN scale"),
            ({"outer": 3e38}, "overflows BF16"),
            (
                {"edit": lambda t: t | {"bias": ("F32", [2], bytes(8))}},
                "bias is not one Splash converts",
            ),
            (
                {"edit": lambda t: t | {"bias": ("BF16", [-2, -1], bytes(4))}},
                "bias is not one Splash converts",
            ),
            (
                {"edit": lambda t: t | {"fc.weight": ("U8", [2, 9], bytes(18))}},
                "fc.weight is not whole groups",
            ),
            (
                {"edit": lambda t: {k: v for k, v in t.items() if "_2" not in k}},
                "scales are not its quantized",
            ),
            (
                {"edit": lambda t: t | {"x.weight_scale": ("F8_E4M3", [1], b"0")}},
                "scales are not its quantized",
            ),
            ({"edit": lambda t: {}}, "holds no tensors"),
        ):
            with self.subTest(options=options):
                source = self.root / str(len(list(self.root.iterdir())))
                release(source, **options)
                with self.assertRaisesRegex(models.ModelError, refusal):
                    self.convert(source, source.name + "-stage")

    def test_overlapping_tensors_are_refused(self):
        # Two names for the same bytes would write them twice.
        source = self.root / "release"
        release(source)
        weights = source / "model.safetensors"
        table = {
            name: {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]}
            for name in ("a", "b")
        }
        encoded = json.dumps(table).encode()
        weights.write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(8))
        with self.assertRaisesRegex(models.ModelError, "tensors overlap"):
            self.convert(source)

    def test_a_tensor_outside_its_data_is_refused(self):
        source = self.root / "release"
        release(source)
        weights = source / "model.safetensors"
        weights.write_bytes(weights.read_bytes()[:-4])
        with self.assertRaisesRegex(models.ModelError, "outside its data"):
            self.convert(source)


class DraftFilesTest(unittest.TestCase):
    """The release's files are linked under draft/nvfp4/ once the engine
    accepts the configuration they convert to."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        headers = self.root / "target"
        headers.mkdir()
        write_target(
            headers / "model.gguf", fixture(family=LIGHTNING), tensor_table(LIGHTNING)
        )
        self.target = upstream.Target(
            "gguf",
            "none",
            CONFIGS / "nemotron-3.5-lightning/config.json",
            headers,
            LIGHTNING,
            {},
        )

    def test_linked_under_nvfp4_once_accepted(self):
        source = self.root / "release"
        release(source)
        files = upstream.draft_files(
            hub.Repository.local_directory(source), self.target
        )
        self.assertEqual(set(files), set(assembly.NVFP4_FILES))
        release(source, quantization=QUANTIZATION | {"group_size": 32})
        with self.assertRaisesRegex(models.ModelError, "groups of 32"):
            upstream.draft_files(hub.Repository.local_directory(source), self.target)
        # A separate mask embedding is refused rather than left behind.
        release(source)
        (source / upstream.DRAFT_MASK_EMBEDDING).write_bytes(b"")
        with self.assertRaisesRegex(models.ModelError, "not one model.safetensors"):
            upstream.draft_files(hub.Repository.local_directory(source), self.target)


class DerivedDraftTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        release(self.root / "release")
        self.files = {
            name: self.root / "release" / Path(name).name
            for name in assembly.NVFP4_FILES
        }
        self.records = {
            path: assembly.file_record(path) for path in self.files.values()
        }

    def derive(self):
        models_root = self.root / "models"
        models_root.mkdir(exist_ok=True)
        with models.installation_lock(models_root):
            return assembly.derived_draft(models_root, self.files, self.records)

    def test_derived_once_under_its_key(self):
        derived = self.derive()
        self.assertEqual(set(derived), {"draft/config.json", "draft/model.safetensors"})
        records = {name: self.records[path] for name, path in self.files.items()}
        key = assembly.draft_key(records)
        self.assertEqual(derived["draft/config.json"].parent.name, key)
        weights = derived["draft/model.safetensors"]
        written = weights.stat().st_mtime_ns
        self.assertEqual(self.derive(), derived)
        self.assertEqual(weights.stat().st_mtime_ns, written)
        changed = records | {
            assembly.NVFP4_FILES[1]: records[assembly.NVFP4_FILES[1]]
            | {"digest": "0" * 64}
        }
        self.assertNotEqual(assembly.draft_key(changed), key)
        # A record holding one of the two is damaged.
        with self.assertRaisesRegex(models.ModelError, "lacks draft/nvfp4/config"):
            assembly.draft_key(
                {assembly.NVFP4_FILES[1]: records[assembly.NVFP4_FILES[1]]}
            )


if __name__ == "__main__":
    unittest.main()

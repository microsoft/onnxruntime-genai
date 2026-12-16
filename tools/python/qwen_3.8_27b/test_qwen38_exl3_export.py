# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import importlib.util
import json
import struct
import sys
import tempfile
import unittest.mock
from pathlib import Path

import numpy as np
from onnx import TensorProto, helper


def _load_exporter():
    module_name = "qwen_3_8_27b_build_package_exl3"
    path = Path(__file__).resolve().with_name("build_package_exl3.py")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


build_package_exl3 = _load_exporter()
Checkpoint = build_package_exl3.Checkpoint
ExternalBlobWriter = build_package_exl3.ExternalBlobWriter
apply_num_blocks = build_package_exl3.apply_num_blocks
rewrite_graph = build_package_exl3.rewrite_graph


class TestExl3Export(unittest.TestCase):
    def checkpoint(self, path: Path) -> Checkpoint:
        tensors = {}
        storage = {}
        for source, rate in (
            ("model.language_model.layers.0.linear_attn.out_proj", 3.5),
            ("model.language_model.layers.0.mlp.gate_proj", 3),
            ("model.language_model.layers.0.mlp.up_proj", 3),
            ("model.language_model.layers.0.mlp.down_proj", 3),
            ("lm_head", 4),
        ):
            tensors[source + ".trellis"] = ("I16", np.zeros((8, 8, int(16 * rate)), dtype="<i2"))
            tensors[source + ".suh"] = ("F16", np.ones(128, dtype="<f2"))
            tensors[source + ".svh"] = ("F16", np.full(128, 0.5, dtype="<f2"))
            tensors[source + ".mul1"] = ("I32", np.array(0x83DCD12D, dtype="<u4").view("<i4"))
            storage[source] = {"quant_format": "exl3", "bits_per_weight": rate, "mul1_multiplier": 0x83DCD12D}
        tensors["model.language_model.layers.0.input_layernorm.weight"] = (
            "BF16", np.array([0x3E80, 0xBE80], dtype="<u2"))
        tensors["model.language_model.layers.0.linear_attn.A_log"] = ("F32", np.array([1.25], dtype="<f4"))
        header, offset, data = {}, 0, bytearray()
        for name, (dtype, a) in tensors.items():
            raw = a.tobytes()
            header[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [offset, offset + len(raw)]}
            offset += len(raw)
            data.extend(raw)
        raw_header = json.dumps(header).encode()
        (path / "model.safetensors").write_bytes(struct.pack("<Q", len(raw_header)) + raw_header + data)
        (path / "model.safetensors.index.json").write_text(json.dumps(
            {"weight_map": dict.fromkeys(tensors, "model.safetensors")}))
        (path / "config.json").write_text(json.dumps({"text_config": {
            "head_dim": 256, "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 1e7},
        }}))
        (path / "quantization_config.json").write_text(json.dumps({"tensor_storage": storage}))
        return Checkpoint(path)

    def template(self):
        nodes = [
            helper.make_node("MatMulPacked", ["X", "blk.0.ssm_out.weight", "", "old_scale"], ["Y"],
                             name="/model/out/MatMulPacked", K=128, N=128, packed_type=103),
            helper.make_node("MatMulPacked", ["Y", "output.band00.weight"], ["band"],
                             name="/lm_head/band00/MatMulPacked"),
            helper.make_node("Gather", ["band", "old_vocab"], ["logits"], name="/lm_head/vocab_gather"),
            helper.make_node("Identity", ["model.layers.0.input_layernorm.weight"], ["norm"]),
            helper.make_node("Identity", ["model.layers.0.linear_attn.A_log"], ["a_log"]),
        ]
        inits = [
            helper.make_tensor("model.layers.0.input_layernorm.weight", TensorProto.BFLOAT16, [2], [0, 0]),
            helper.make_tensor("model.layers.0.linear_attn.A_log", TensorProto.FLOAT, [1], [0]),
        ]
        return helper.make_model(helper.make_graph(nodes, "template", [], [], inits))

    def test_replaces_fractional_projection_head_and_hf_norms(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            cp = self.checkpoint(path)
            model = self.template()
            blob = ExternalBlobWriter(path, "small.data")
            try:
                inits, rates = rewrite_graph(model, cp, blob, draft=False)
            finally:
                blob.close()
            attrs = {a.name: helper.get_attribute_value(a) for a in model.graph.node[0].attribute}
            self.assertEqual(attrs["packed_type"], 123)
            self.assertEqual(attrs["trellis_desc"], [1, 128, 1, 1, 128, 1, 0])
            self.assertEqual(len(model.graph.node[0].input), 5)
            self.assertEqual(model.graph.node[0].input[2], "")
            self.assertTrue(model.graph.node[0].input[3].endswith(".suh"))
            self.assertTrue(model.graph.node[0].input[4].endswith(".svh"))
            self.assertEqual(model.graph.node[1].output[0], "logits")
            self.assertNotIn("Gather", [n.op_type for n in model.graph.node])
            self.assertEqual(rates, {3.5: 1, 4: 1})
            norm = inits["model.layers.0.input_layernorm.weight"]
            ext = {e.key: e.value for e in norm.external_data}
            raw = (path / "small.data").read_bytes()
            offset = int(ext["offset"])
            got = np.frombuffer(raw[offset:offset + 4], dtype="<u2")
            np.testing.assert_array_equal(got, np.array([0x3FA0, 0x3F40], dtype="<u2"))
            self.assertEqual(float(cp.read("model.language_model.layers.0.linear_attn.A_log")[0]), 1.25)
            self.assertTrue(all(not n.startswith(("blk.", "output.")) for n in inits))

    def test_banded_head_keeps_row_selection_and_output_dtype(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            cp = self.checkpoint(path)
            model = self.template()
            nodes = list(model.graph.node)
            nodes[1:3] = [
                helper.make_node("Gather", ["Y", "logits_indices"], ["selected"],
                                 name="/lm_head/selected_hidden_states/Gather", axis=0),
                helper.make_node("MatMulPacked", ["selected", "output.band00.weight"], ["band0"],
                                 name="/lm_head/band00/MatMulPacked", output_dtype=TensorProto.FLOAT),
                helper.make_node("MatMulPacked", ["selected", "output.band01.weight"], ["band1"],
                                 name="/lm_head/band01/MatMulPacked", output_dtype=TensorProto.FLOAT),
                helper.make_node("Concat", ["band0", "band1"], ["bands"], name="/lm_head/Concat", axis=-1),
                helper.make_node("Gather", ["bands", "old_vocab"], ["logits"], name="/lm_head/vocab_gather", axis=-1),
            ]
            del model.graph.node[:]
            model.graph.node.extend(nodes)
            blob = ExternalBlobWriter(path, "small.data")
            try:
                rewrite_graph(model, cp, blob, draft=False)
            finally:
                blob.close()
            head = [n for n in model.graph.node if "/lm_head/" in n.name]
            self.assertEqual([n.name for n in head], ["/lm_head/selected_hidden_states/Gather", "/lm_head/MatMulPacked"])
            self.assertEqual(list(head[1].input[:1]) + list(head[1].output), ["selected", "logits"])
            attrs = {a.name: helper.get_attribute_value(a) for a in head[1].attribute}
            self.assertEqual(attrs["output_dtype"], TensorProto.FLOAT)

    def test_rejects_template_without_packed_lm_head(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            cp = self.checkpoint(path)
            model = self.template()
            model.graph.node[1].op_type = "MatMulNBits"
            model.graph.node[1].name = "/lm_head/MatMulNBits"
            blob = ExternalBlobWriter(path, "small.data")
            try:
                with self.assertRaisesRegex(ValueError, "found Gather, MatMulNBits.*Template requirements"):
                    rewrite_graph(model, cp, blob, draft=False)
            finally:
                blob.close()

    def test_rejects_wrong_codebook_and_truncated_shards(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            cp = self.checkpoint(path)
            cp.quant["tensor_storage"]["lm_head"]["mul1_multiplier"] = 1
            blob = ExternalBlobWriter(path, "small.data")
            try:
                with self.assertRaisesRegex(ValueError, "unsupported mul1 multiplier"):
                    rewrite_graph(self.template(), cp, blob, draft=False)
            finally:
                blob.close()
            shard = path / "model.safetensors"
            shard.write_bytes(shard.read_bytes()[:-2])
            with self.assertRaisesRegex(ValueError, "invalid safetensors offsets or size"):
                Checkpoint(path)

    def test_rewrites_fused_nariq_mlp_to_native_exl3(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            cp = self.checkpoint(path)
            model = self.template()
            fused = [
                helper.make_node(
                    "MatMulPacked", ["X", "blk.0.ffn_gate.weight", "", "s", "pre", ""], ["gate"],
                    name="/model/layers.0/mlp/gate_proj/MatMulPacked", K=128, N=128, packed_type=103,
                    trellis_desc=[0, 0, 1, 0, 0, 1, 0],
                ),
                helper.make_node(
                    "MatMulPacked", ["X", "blk.0.ffn_up.weight", "", "s", "pre", ""], ["up"],
                    name="/model/layers.0/mlp/up_proj/MatMulPacked", K=128, N=128, packed_type=103,
                    trellis_desc=[0, 0, 1, 0, 0, 1, 0],
                ),
                helper.make_node(
                    "TrellisSwiGLURht", ["gate", "up", "gate_post", "up_post", "down_pre"], ["mid"],
                    name="/model/layers.0/mlp/TrellisSwiGLURht", domain="com.microsoft", block_size=256,
                ),
                helper.make_node(
                    "MatMulPacked", ["mid", "blk.0.ffn_down.weight", "", "s", "", "post"], ["out"],
                    name="/model/layers.0/mlp/down_proj/MatMulPacked", K=128, N=128, packed_type=103,
                    trellis_desc=[0, 0, 1, 0, 0, 1, 0],
                ),
            ]
            model.graph.node.extend(fused)
            for name in ("gate_post", "up_post", "down_pre"):
                model.graph.initializer.append(helper.make_tensor(name, TensorProto.FLOAT, [1], [1.0]))
            blob = ExternalBlobWriter(path, "small.data")
            try:
                inits, _ = rewrite_graph(model, cp, blob, draft=False)
            finally:
                blob.close()
            mlp = [node for node in model.graph.node if "/mlp/" in node.name]
            self.assertEqual([node.op_type for node in mlp], ["MatMulPacked", "MatMulPacked", "Mul", "MatMulPacked"])
            gate_attrs = {a.name: helper.get_attribute_value(a) for a in mlp[0].attribute}
            self.assertEqual(gate_attrs["activation_type"], b"silu")
            self.assertEqual(gate_attrs["trellis_desc"], [1, 128, 1, 1, 128, 1, 0])
            self.assertEqual(list(mlp[2].input), ["gate", "up"])
            self.assertEqual(list(mlp[2].output), ["mid"])
            self.assertEqual(mlp[3].input[0], "mid")
            self.assertTrue(all(name not in inits for name in ("gate_post", "up_post", "down_pre")))

    def test_cpu_embedding_removes_gpu_weight_and_exposes_input(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            cp = self.checkpoint(path)
            cp.tensors["model.language_model.embed_tokens.weight"] = {"dtype": "BF16", "shape": [248320, 5120]}
            model = self.template()
            model.graph.node.insert(0, helper.make_node(
                "GatherPacked", ["old_embed", "input_ids"], ["inputs_embeds"], name="/model/embed_tokens/GatherPacked"))
            model.graph.input.append(helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["num_tokens"]))
            blob = ExternalBlobWriter(path, "small.data")
            try:
                inits, _ = rewrite_graph(model, cp, blob, draft=False, cpu_embed=True)
            finally:
                blob.close()
            self.assertEqual([vi.name for vi in model.graph.input], ["inputs_embeds"])
            self.assertEqual(model.graph.input[0].type.tensor_type.elem_type, TensorProto.BFLOAT16)
            self.assertNotIn("GatherPacked", [n.op_type for n in model.graph.node])
            self.assertNotIn("model.embed_tokens.weight", inits)

    def test_num_blocks_overrides_every_profile_tier(self):
        cfg = {"engine": {"dynamic_batching": {"num_blocks": 64}}, "runtime_profiles": [
            {"overlay": {"engine": {"dynamic_batching": {"num_blocks": 128, "max_batch_size": 2}}}},
            {"overlay": {"engine": {"dynamic_batching": {"max_batch_size": 4}}}},
            {"overlay": {"model": {}}},
        ]}
        apply_num_blocks(cfg, 32)
        self.assertEqual(cfg["engine"]["dynamic_batching"]["num_blocks"], 32)
        profiles = cfg["runtime_profiles"]
        self.assertEqual(profiles[0]["overlay"]["engine"]["dynamic_batching"], {"num_blocks": 32, "max_batch_size": 2})
        self.assertEqual(profiles[1]["overlay"]["engine"]["dynamic_batching"], {"max_batch_size": 4})
        self.assertEqual(profiles[2], {"overlay": {"model": {}}})

    def test_build_stages_output_and_cleans_up_on_failure(self):
        def fake_build(source, template, output, **kwargs):
            output.mkdir()
            (output / "model.onnx").write_bytes(b"x")
            if kwargs["num_blocks"] == 1:
                raise RuntimeError("export failed")
            return {"output": str(output)}

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "pkg"
            with unittest.mock.patch.object(build_package_exl3, "_build", side_effect=fake_build):
                with self.assertRaisesRegex(RuntimeError, "export failed"):
                    build_package_exl3.build(Path("src"), Path("tpl"), out, target_only=True, num_blocks=1)
                self.assertFalse(out.exists())
                self.assertFalse(out.with_name("pkg.partial").exists())
                info = build_package_exl3.build(Path("src"), Path("tpl"), out, target_only=True)
                self.assertEqual(info["output"], str(out))
                self.assertTrue((out / "model.onnx").exists())
                self.assertEqual(json.loads((out / "exl3_export.json").read_text())["output"], str(out))
                with self.assertRaises(FileExistsError):
                    build_package_exl3.build(Path("src"), Path("tpl"), out, target_only=True)

    def test_build_rejects_staging_overlap_before_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "pkg"
            staging = root / "pkg.partial"
            source = staging / "checkpoint"
            source.mkdir(parents=True)
            sentinel = source / "weights"
            sentinel.write_bytes(b"keep")
            with self.assertRaisesRegex(SystemExit, "must not be"):
                build_package_exl3.build(source, root / "template", out, target_only=True)
            self.assertEqual(sentinel.read_bytes(), b"keep")
            with self.assertRaisesRegex(SystemExit, "must not be"):
                build_package_exl3.build(root / "source", source, out, target_only=True)
            self.assertEqual(sentinel.read_bytes(), b"keep")

    def test_tokenizer_optional_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / "src", Path(directory) / "out"
            source.mkdir()
            out.mkdir()
            (source / "tokenizer.json").write_text("{}")
            with self.assertRaises(FileNotFoundError):
                build_package_exl3.copy_checkpoint_tokenizer_assets(source, out)
            (source / "tokenizer_config.json").write_text('{"chat_template":"inline"}')
            build_package_exl3.copy_checkpoint_tokenizer_assets(source, out)
            self.assertEqual((out / "tokenizer_config.json").read_text(), '{"chat_template":"inline"}')
            self.assertFalse((out / "generation_config.json").exists())
            (source / "generation_config.json").write_text("{}")
            build_package_exl3.copy_checkpoint_tokenizer_assets(source, out)
            self.assertTrue((out / "generation_config.json").is_file())

    def test_accepts_existing_exl3_package_as_template(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            cp = self.checkpoint(path)
            model = self.template()
            blob1 = ExternalBlobWriter(path, "small1.data")
            try:
                rewrite_graph(model, cp, blob1, draft=False)
            finally:
                blob1.close()
            # Re-exporting from the already-exported EXL3 graph (single /lm_head/MatMulPacked, HF tensor names) works.
            blob2 = ExternalBlobWriter(path, "small2.data")
            try:
                inits2, rates2 = rewrite_graph(model, cp, blob2, draft=False)
            finally:
                blob2.close()
            self.assertEqual(rates2, {3.5: 1, 4: 1})
            self.assertIn("lm_head.trellis", inits2)
            self.assertIn("model.language_model.layers.0.linear_attn.out_proj.trellis", inits2)


if __name__ == "__main__":
    unittest.main()

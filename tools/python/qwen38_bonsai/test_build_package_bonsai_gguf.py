# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
import json
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
from onnx import TensorProto

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_package_bonsai_gguf import (
    ExternalBlobWriter,
    build_model_onnx,
    build_mtp_onnx,
    export_package,
    parse_prism_hadamard_contract,
    synthesize_tokenizer_assets_from_gguf,
    write_genai_config,
)


def _make_bonsai_fixture(root: Path, *, with_mtp: bool = False, tied_output: bool = False):
    hidden = 128
    inter = 256
    vocab = 128
    block_size = 128
    weight_names = [
        "blk.0.attn_qkv.weight",
        "blk.0.attn_gate.weight",
        "blk.0.ssm_out.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
        "blk.1.attn_q.weight",
        "blk.1.attn_k.weight",
        "blk.1.attn_v.weight",
        "blk.1.attn_output.weight",
        "blk.1.ffn_gate.weight",
        "blk.1.ffn_up.weight",
        "blk.1.ffn_down.weight",
    ]
    if not tied_output:
        weight_names.insert(0, "output.weight")

    signs_128 = [1 if i % 2 == 0 else -1 for i in range(hidden)]
    signs_256 = [-1 if i % 3 == 0 else 1 for i in range(inter)]
    signs_384 = [1 if i % 5 != 0 else -1 for i in range(3 * hidden)]
    metadata = {
        "general.architecture": "qwen35",
        "prism.hadamard.version": 2 if tied_output else 1,
        "prism.hadamard.tied_output": tied_output,
        "prism.hadamard.block_size": block_size,
        "prism.hadamard.transform": "normalized-sylvester-walsh-hadamard",
        "prism.hadamard.axis": "input-last-dimension",
        "prism.hadamard.sign_mode": "explicit",
        "prism.hadamard.sign_widths": [hidden, inter, 3 * hidden],
        "prism.hadamard.sign_values": signs_128 + signs_256 + signs_384,
        "prism.hadamard.weight_names": weight_names,
        "prism.hadamard.inverse_weight_names": ["token_embd.weight"],
        "prism.hadamard.gdn_v_grouped": True,
        "qwen35.block_count": 3 if with_mtp else 2,
        "qwen35.nextn_predict_layers": 1 if with_mtp else 0,
        "qwen35.context_length": 32,
        "qwen35.embedding_length": hidden,
        "qwen35.feed_forward_length": inter,
        "qwen35.attention.head_count": 1,
        "qwen35.attention.head_count_kv": 1,
        "qwen35.attention.key_length": 128,
        "qwen35.rope.dimension_count": 32,
        "qwen35.rope.freq_base": 10000.0,
        "qwen35.rope.dimension_sections": [16, 0, 0, 0],
        "qwen35.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen35.full_attention_interval": 2,
        "qwen35.ssm.conv_kernel": 4,
        "qwen35.ssm.state_size": 128,
        "qwen35.ssm.group_count": 1,
        "qwen35.ssm.time_step_rank": 3,
        "qwen35.ssm.inner_size": 3 * hidden,
        "tokenizer.ggml.tokens": ["a", "b", "<|endoftext|>", "<|im_end|>", "<|fim_prefix|>"],
        "tokenizer.ggml.merges": ["a b"],
        "tokenizer.ggml.token_type": [1, 1, 3, 3, 3],
        "tokenizer.ggml.eos_token_id": 3,
        "tokenizer.ggml.padding_token_id": 2,
        "tokenizer.chat_template": "{{ messages }}",
    }

    tensors = {}

    def ptq1_mat(name: str, k: int, n: int):
        tensors[name] = {"dims": [k, n], "ggml_type": 143, "data_offset": 0, "n_bytes": (k // 128) * 28 * n}

    def q4_mat(name: str, k: int, n: int):
        tensors[name] = {"dims": [k, n], "ggml_type": 2, "data_offset": 0, "n_bytes": (k // 32) * 18 * n}

    ptq1_mat("token_embd.weight", hidden, vocab)
    if not tied_output:
        ptq1_mat("output.weight", hidden, vocab)

    # Layer 0: linear GDN
    ptq1_mat("blk.0.attn_qkv.weight", hidden, 2 * hidden + 3 * hidden)
    ptq1_mat("blk.0.attn_gate.weight", hidden, 3 * hidden)
    ptq1_mat("blk.0.ssm_out.weight", 3 * hidden, hidden)
    ptq1_mat("blk.0.ffn_gate.weight", hidden, inter)
    ptq1_mat("blk.0.ffn_up.weight", hidden, inter)
    ptq1_mat("blk.0.ffn_down.weight", inter, hidden)

    # Layer 1: full attention
    ptq1_mat("blk.1.attn_q.weight", hidden, 2 * hidden)
    ptq1_mat("blk.1.attn_k.weight", hidden, hidden)
    ptq1_mat("blk.1.attn_v.weight", hidden, hidden)
    ptq1_mat("blk.1.attn_output.weight", hidden, hidden)
    ptq1_mat("blk.1.ffn_gate.weight", hidden, inter)
    ptq1_mat("blk.1.ffn_up.weight", hidden, inter)
    ptq1_mat("blk.1.ffn_down.weight", inter, hidden)

    if with_mtp:
        q4_mat("blk.2.nextn.eh_proj.weight", 2 * hidden, hidden)
        q4_mat("blk.2.attn_q.weight", hidden, 2 * hidden)
        q4_mat("blk.2.attn_k.weight", hidden, hidden)
        q4_mat("blk.2.attn_v.weight", hidden, hidden)
        q4_mat("blk.2.attn_output.weight", hidden, hidden)
        q4_mat("blk.2.ffn_gate.weight", hidden, inter)
        q4_mat("blk.2.ffn_up.weight", hidden, inter)
        q4_mat("blk.2.ffn_down.weight", inter, hidden)

    numpy_tensors = {
        "output_norm.weight": np.ones((hidden,), dtype=np.float32),
        "blk.0.attn_norm.weight": np.ones((hidden,), dtype=np.float32),
        "blk.0.post_attention_norm.weight": np.ones((hidden,), dtype=np.float32),
        "blk.0.ssm_alpha.weight": np.full((3, hidden), 0.05, dtype=np.float32),
        "blk.0.ssm_beta.weight": np.full((3, hidden), 0.05, dtype=np.float32),
        "blk.0.ssm_conv1d.weight": np.full((5 * hidden, 4), 0.1, dtype=np.float32),
        "blk.0.ssm_a": np.array([-0.1, -0.2, -0.3], dtype=np.float32),
        "blk.0.ssm_dt.bias": np.array([1.0, 2.0, 3.0], dtype=np.float32),
        "blk.0.ssm_norm.weight": np.ones((128,), dtype=np.float32),
        "blk.1.attn_norm.weight": np.ones((hidden,), dtype=np.float32),
        "blk.1.post_attention_norm.weight": np.ones((hidden,), dtype=np.float32),
        "blk.1.attn_q_norm.weight": np.ones((128,), dtype=np.float32),
        "blk.1.attn_k_norm.weight": np.ones((128,), dtype=np.float32),
        "blk.2.nextn.enorm.weight": np.ones((hidden,), dtype=np.float32),
        "blk.2.nextn.hnorm.weight": np.ones((hidden,), dtype=np.float32),
        "blk.2.nextn.shared_head_norm.weight": np.ones((hidden,), dtype=np.float32),
        "blk.2.attn_norm.weight": np.ones((hidden,), dtype=np.float32),
        "blk.2.post_attention_norm.weight": np.ones((hidden,), dtype=np.float32),
        "blk.2.attn_q_norm.weight": np.ones((128,), dtype=np.float32),
        "blk.2.attn_k_norm.weight": np.ones((128,), dtype=np.float32),
    }
    for k, arr in numpy_tensors.items():
        tensors[k] = {"dims": list(reversed(arr.shape)), "ggml_type": 0, "data_offset": 0, "n_bytes": 4}

    gguf_file = root / "fixture.gguf"
    gguf_file.write_bytes(b"fixture")
    return SimpleNamespace(
        metadata=metadata,
        tensors=tensors,
        path=gguf_file,
        read_numpy=lambda name: numpy_tensors[name].copy(),
    )


class BonsaiExporterTest(unittest.TestCase):
    def test_export_refuses_to_delete_gguf_in_staging(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "package"
            source = out.with_suffix(".partial") / "source.gguf"
            source.parent.mkdir()
            source.write_bytes(b"checkpoint")
            with self.assertRaisesRegex(SystemExit, "contain --gguf"):
                export_package(source, out)
            self.assertEqual(source.read_bytes(), b"checkpoint")
            self.assertFalse(out.exists())

    def test_export_uses_reserved_checkpoint_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gr = _make_bonsai_fixture(root)
            source = gr.path.rename(root / "gguf_small_weights.data")
            gr.path = source
            original = source.read_bytes()
            out = root / "package"
            with (
                unittest.mock.patch("build_package_bonsai_gguf.BonsaiGgufReader", return_value=gr),
                unittest.mock.patch("build_package_bonsai_gguf.copy_or_synthesize_tokenizer_assets"),
            ):
                export_package(source, out, exclude_mtp=True)
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual((out / "weights.gguf").read_bytes(), original)
            model = onnx.load(out / "model.onnx", load_external_data=False)
            self.assertTrue(any(e.value == "weights.gguf" for t in model.graph.initializer for e in t.external_data))

    def test_hadamard_contract_and_memoized_rotations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gr = _make_bonsai_fixture(root)
            hdmd = parse_prism_hadamard_contract(gr.metadata)
            info = build_model_onnx(gr, hdmd, "fixture.gguf", root, io_dtype=TensorProto.FLOAT16, fuse_hadamard=False)
            self.assertEqual(info["num_layers"], 2)

            model = onnx.load(root / "model.onnx", load_external_data=False)
            fwht_nodes = [n for n in model.graph.node if n.op_type == "FastWalshHadamard"]
            # Expected FWHT count for 1 GDN + 1 FullAttn + embed + lm_head:
            # embed(1) + layer0(in_rot + out_proj + mlp_in + mlp_down = 4)
            #          + layer1(in_rot + o_proj + mlp_in + mlp_down = 4) + lm_head(1) = 10
            self.assertEqual(len(fwht_nodes), 10)

            by_name = {n.name: n for n in model.graph.node}
            # GDN qkv & z share rotated input, while a_proj & b_proj read unrotated norm_out!
            qkv = by_name["/model/layers.0/linear_attn/qkv_proj/MatMulPacked"]
            z = by_name["/model/layers.0/linear_attn/z_proj/MatMulPacked"]
            a_proj = by_name["/model/layers.0/linear_attn/a_proj/MatMulPacked"]
            b_proj = by_name["/model/layers.0/linear_attn/b_proj/MatMulPacked"]
            self.assertEqual(qkv.input[0], z.input[0])
            self.assertEqual(a_proj.input[0], "/model/layers.0/input_layernorm/output_0")
            self.assertEqual(b_proj.input[0], "/model/layers.0/input_layernorm/output_0")
            self.assertNotEqual(qkv.input[0], a_proj.input[0])

            # Full-attn Q, K, V share a single rotated input.
            q = by_name["/model/layers.1/attn/q_proj/MatMulPacked"]
            k = by_name["/model/layers.1/attn/k_proj/MatMulPacked"]
            v = by_name["/model/layers.1/attn/v_proj/MatMulPacked"]
            self.assertEqual(q.input[0], k.input[0])
            self.assertEqual(q.input[0], v.input[0])

            # Embedding inverse FWHT applies signs as post_scale (input[2]), with empty pre_scale (input[1]).
            emb_fwht = by_name["/model/embed_tokens/FastWalshHadamard"]
            self.assertEqual(emb_fwht.input[1], "")
            self.assertEqual(emb_fwht.input[2], "prism.hadamard.signs.128")

    def test_mtp_and_cpu_embed_and_tied_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gr = _make_bonsai_fixture(root, with_mtp=True, tied_output=True)
            hdmd = parse_prism_hadamard_contract(gr.metadata)
            blob = ExternalBlobWriter(root, "gguf_small_weights.data")
            try:
                info = build_model_onnx(
                    gr,
                    hdmd,
                    "fixture.gguf",
                    root,
                    io_dtype=TensorProto.FLOAT16,
                    cpu_embed=True,
                    include_hidden_states=True,
                    state_update_capacity=3,
                    blob=blob,
                    fuse_hadamard=False,
                )
                mtp_info = build_mtp_onnx(
                    gr,
                    hdmd,
                    "fixture.gguf",
                    root,
                    info["inits"],
                    blob,
                    io_dtype=TensorProto.FLOAT16,
                    fuse_hadamard=False,
                )
            finally:
                blob.close()

            self.assertEqual(info["num_layers"], 2)  # 3 - 1 NextN block
            self.assertTrue((root / "embedding.onnx").is_file())
            self.assertTrue((root / "mtp.onnx").is_file())

            mtp = onnx.load(root / "mtp.onnx", load_external_data=False)
            mtp_by_name = {n.name: n for n in mtp.graph.node}
            # Q4_0 eh_proj is unrotated; shared tied LM head IS rotated!
            self.assertEqual(mtp_by_name["/model/mtp/fc/MatMulPacked"].input[0], "/model/mtp/fc/Concat/output_0")
            self.assertEqual(
                mtp_by_name["/mtp/lm_head/MatMulPacked"].input[0], "/mtp/lm_head/FastWalshHadamard/output_0"
            )
            shared_names = {d["name"] for d in mtp_info["shared_descriptors"]}
            self.assertIn("model.embed_tokens.weight", shared_names)

            write_genai_config(root, info, cpu_embed=True, num_blocks=8, mtp_info=mtp_info, max_draft_tokens=3)
            cfg = json.loads((root / "genai_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["speculative"]["max_draft_tokens"], 3)
            self.assertEqual(cfg["model"]["decoder"]["state_update_capacity"], 3)

    def test_fused_input_hadamard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gr = _make_bonsai_fixture(root, with_mtp=True)
            hdmd = parse_prism_hadamard_contract(gr.metadata)
            blob = ExternalBlobWriter(root, "gguf_small_weights.data")
            try:
                info = build_model_onnx(
                    gr, hdmd, "fixture.gguf", root, io_dtype=TensorProto.FLOAT16, include_hidden_states=True, blob=blob
                )
                build_mtp_onnx(gr, hdmd, "fixture.gguf", root, info["inits"], blob, io_dtype=TensorProto.FLOAT16)
            finally:
                blob.close()

            for graph_file in ("model.onnx", "mtp.onnx"):
                model = onnx.load(root / graph_file, load_external_data=False)
                fused = [n for n in model.graph.node if any(a.name == "input_hadamard_block_size" for a in n.attribute)]
                self.assertTrue(fused, graph_file)
                for n in fused:
                    self.assertEqual(n.op_type, "MatMulPacked")
                    self.assertEqual(onnx.helper.get_node_attr_value(n, "input_hadamard_block_size"), 128)
                    self.assertEqual(len(n.input), 6)
                    self.assertEqual(list(n.input[2:5]), [""] * 3)
                    self.assertTrue(n.input[5].startswith("prism.hadamard.signs."))
                # Only FWHT nodes with a non-MatMulPacked consumer remain (the embedding's inverse transform).
                for n in model.graph.node:
                    if n.op_type == "FastWalshHadamard":
                        self.assertEqual(n.input[1], "")

            by_name = {n.name: n for n in onnx.load(root / "model.onnx", load_external_data=False).graph.node}
            qkv = by_name["/model/layers.0/linear_attn/qkv_proj/MatMulPacked"]
            a_proj = by_name["/model/layers.0/linear_attn/a_proj/MatMulPacked"]
            self.assertEqual(qkv.input[0], "/model/layers.0/input_layernorm/output_0")
            self.assertEqual(len(a_proj.input), 2)

    def test_synthesize_tokenizer_from_gguf_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gr = _make_bonsai_fixture(root)
            synthesize_tokenizer_assets_from_gguf(gr, root)
            tj = json.loads((root / "tokenizer.json").read_text(encoding="utf-8"))
            self.assertEqual(tj["model"]["vocab"], {"a": 0, "b": 1})
            self.assertEqual(tj["model"]["merges"], [["a", "b"]])
            by_content = {item["content"]: item["special"] for item in tj["added_tokens"]}
            self.assertTrue(by_content["<|endoftext|>"])
            self.assertFalse(by_content["<|fim_prefix|>"])
            self.assertEqual((root / "chat_template.jinja").read_text(encoding="utf-8"), "{{ messages }}")


if __name__ == "__main__":
    unittest.main()

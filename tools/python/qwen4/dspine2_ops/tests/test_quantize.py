# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""dspine2_quantize: the policy rules, and the ``Gemm`` -> prepacked ``MatMulNBits`` rewrite checked in ORT against the
quantize-dequantize reference (stock ops only: no custom-op library is needed)."""

import copy

import dspine2_quantize as dq
import pytest
import torch
from onnx import TensorProto, helper

K = 256
ROWS = 7
FPA_INTB = {"ep.cuda.fpa_intb_gemm": "1"}
SHAPES = {"dense": (ROWS, 128), "q": (ROWS, 128), "kv": (ROWS, 64), "proj": (ROWS, 128), "kept": (ROWS, 64), "odd": (ROWS, 96), "rows": (3, K)}


def test_policy_rules():
    policy = dq.QuantPolicy.parse("lm_head_w=4,layers_*_qsa_*=8,layers_1_qsa_o_proj=4,layers_*_mlp_*=16")
    assert policy.bits("lm_head_w") == 4
    assert policy.bits("layers_0_qsa_w_qkv") == 8
    assert policy.bits("layers_1_qsa_o_proj") == 8  # the first matching rule wins
    assert policy.bits("layers_2_mlp_down") == 16
    assert policy.bits("tail_w_gu") == 16  # no rule: BF16
    everything = dq.QuantPolicy.parse("int4")
    assert everything.bits("tail_w_gu") == 4
    assert everything.bits("embed_w") == 16  # gathered, never an operand of MatMulNBits
    assert everything.bits("gdn_w_all_35") == 4  # 17 rows: needs the 17..24 row tensor-core GEMV of ONNX Runtime
    assert dq.QuantPolicy.parse("gdn_w_all_*=16,*=4").bits("gdn_w_all_35") == 16  # without it BF16 is faster
    assert dq.QuantPolicy.parse("p1,layers_*_mlp_*=8").rules == (("lm_head_w", 4), ("layers_*_mlp_*", 8))
    assert dq.QuantPolicy.parse("none").rules == ()
    for bad in ("lm_head_w", "lm_head_w=5", "=4"):
        with pytest.raises(ValueError, match="bad quantization rule"):
            dq.QuantPolicy.parse(bad)


def test_tail_weights_are_four_bit_all_or_nothing():
    assert dq.QuantPolicy.parse("int4").tail_int4()
    assert dq.QuantPolicy.parse("*=4").tail_int4()
    for spec in ("none", "p1", "int8", "tail_*=16,innov_*=16,*=4"):
        assert not dq.QuantPolicy.parse(spec).tail_int4(), spec
    with pytest.raises(ValueError, match="all as 4-bit or all as BF16"):
        dq.QuantPolicy.parse("tail_w_gu=8,*=4").tail_int4()


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


@needs_cuda
def test_fake_quantize_matches_the_encoding():
    torch.manual_seed(0)
    weight = torch.randn(64, K, device="cuda").bfloat16()
    errors = {}
    for bits in (4, 8):
        for method in ("mse", "max"):
            fake = dq.fake_quantize(weight, bits, method)
            assert fake.dtype == weight.dtype and fake.shape == weight.shape
            if bits == 4:  # symmetric 4-bit blocks of 32 hold at most 16 distinct values
                assert max(len(torch.unique(block)) for block in fake.view(-1, 32)) <= 16
            errors[bits, method] = ((fake.float() - weight.float()).norm() / weight.float().norm()).item()
    assert errors[4, "mse"] <= errors[4, "max"] < 0.15
    assert errors[8, "mse"] == errors[8, "max"] < 0.01  # 8-bit weights always use the maximum


def tensor_proto(name: str, value: torch.Tensor):
    return helper.make_tensor(name, TensorProto.BFLOAT16, list(value.shape), value.view(torch.int16).cpu().numpy().tobytes(), raw=True)


def build_model(weights: dict[str, torch.Tensor]):
    """Plain ``Gemm`` of every weight, a ``Split`` of ``w_qkv``, and a ``Gather`` on ``w_shared`` (as the shortlist rows)."""

    bf16 = TensorProto.BFLOAT16
    nodes = [
        helper.make_node("Gemm", ["x", "w_dense"], ["dense"], transB=1),
        helper.make_node("Split", ["w_qkv", "split_sizes"], ["w_q", "w_kv"], axis=0),
        helper.make_node("Gemm", ["x", "w_q"], ["q"], transB=1),
        helper.make_node("Gemm", ["x", "w_kv"], ["kv"], transB=1),
        helper.make_node("Gemm", ["x", "w_shared"], ["proj"], transB=1),
        helper.make_node("Gather", ["w_shared", "ids"], ["rows"], axis=0),
        helper.make_node("Gemm", ["x", "w_keep"], ["kept"], transB=1),
        helper.make_node("Gemm", ["x", "w_odd"], ["odd"], transB=1),
    ]
    outputs = [helper.make_tensor_value_info(name, bf16, list(shape)) for name, shape in SHAPES.items()]
    graph = helper.make_graph(
        nodes,
        "quantize_test",
        [helper.make_tensor_value_info("x", bf16, [ROWS, K]), helper.make_tensor_value_info("ids", TensorProto.INT64, [3])],
        outputs,
        [*(tensor_proto(name, value) for name, value in weights.items()), helper.make_tensor("split_sizes", TensorProto.INT64, [2], [128, 64])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


def op_counts(model):
    counts = {}
    for node in model.graph.node:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    return counts


def run(model, x, ids):
    """``model``: a ModelProto or the path of a model file; returns every output."""

    from dspine2_ops.testing import GraphRunner

    outputs = {name: (shape, torch.bfloat16) for name, shape in SHAPES.items()}
    return GraphRunner(model, {"x": x, "ids": ids}, outputs, lib=False, config=FPA_INTB).run()


@needs_cuda
@pytest.mark.parametrize("through_files", [False, True])
def test_gemm_to_prepacked_matmulnbits(through_files, tmp_path):
    ir = pytest.importorskip("onnx_ir")
    pytest.importorskip("onnxruntime")
    import onnx

    torch.manual_seed(0)
    weights = {
        "w_dense": torch.randn(128, K, device="cuda").bfloat16() * 0.05,
        "w_qkv": torch.randn(192, K, device="cuda").bfloat16() * 0.05,
        "w_shared": torch.randn(128, K, device="cuda").bfloat16() * 0.05,
        "w_keep": torch.randn(64, K, device="cuda").bfloat16() * 0.05,
        "w_odd": torch.randn(96, K, device="cuda").bfloat16() * 0.05,  # N = 96 is no multiple of 64: INT4 is unsupported
    }
    source = build_model(weights)
    policy = dq.QuantPolicy.parse("w_dense=4,w_qkv=8,w_shared=4,w_odd=4")

    if through_files:
        path = tmp_path / "drafter.onnx"
        # onnx.save moves the weights of the proto it saves to the external file: save a copy
        onnx.save(copy.deepcopy(source), path, save_as_external_data=True, all_tensors_to_one_file=True, location="drafter.onnx.data", size_threshold=0)
        records = dq.quantize_onnx(path, tmp_path / "q" / "drafter.onnx", policy)
        quantized = onnx.load(tmp_path / "q" / "drafter.onnx", load_external_data=False)
        assert (tmp_path / "q" / "drafter.onnx.data").exists()
        runnable = str(tmp_path / "q" / "drafter.onnx")
    else:
        model = ir.from_proto(source)
        records = dq.quantize_model(model, policy)
        quantized = runnable = ir.to_proto(model)

    assert sorted((r["name"], r["rows"][0], r["rows"][1], r["bits"], r["nodes"]) for r in records) == [
        ("w_dense", 0, 128, 4, 1),
        ("w_qkv", 0, 128, 8, 1),
        ("w_qkv", 128, 192, 8, 1),
        ("w_shared", 0, 128, 4, 1),
    ]
    assert all(r["rel_error"] < 0.15 for r in records)
    # w_keep (no rule) and w_odd (unsupported shape) stay BF16 Gemms; the Split and the weights nothing reads are gone
    assert op_counts(quantized) == {"MatMulNBits": 4, "Gemm": 2, "Gather": 1}
    names = {tensor.name for tensor in quantized.graph.initializer}
    assert {"w_keep", "w_odd", "w_shared"} <= names  # w_shared: the Gather still reads its BF16 rows
    assert "w_dense" not in names and "w_qkv" not in names
    assert {"w_dense.q4.qweight", "w_dense.q4.scales", "w_qkv.q8.r128.qweight"} <= names
    node = next(n for n in quantized.graph.node if n.op_type == "MatMulNBits")
    assert node.domain == "com.microsoft"
    assert {a.name: a.i for a in node.attribute} == {"K": K, "N": 128, "bits": 4, "block_size": 32, "accuracy_level": 0, "weight_prepacked": 1}

    x = torch.randn(ROWS, K, device="cuda").bfloat16()
    ids = torch.tensor([5, 0, 100], device="cuda")
    want_source = run(source, x, ids)
    got = run(runnable, x, ids)

    def fake(name, bits, rows=slice(None)):
        return dq.fake_quantize(weights[name][rows], bits).float()

    reference = {
        "dense": x.float() @ fake("w_dense", 4).T,
        "q": x.float() @ fake("w_qkv", 8, slice(0, 128)).T,
        "kv": x.float() @ fake("w_qkv", 8, slice(128, 192)).T,
        "proj": x.float() @ fake("w_shared", 4).T,
    }
    for name, want in reference.items():
        error = ((got[name].float() - want).norm() / want.norm()).item()
        assert error < 0.02, (name, error)
    for name in ("kept", "odd", "rows"):  # untouched nodes: identical to the original model
        assert torch.equal(got[name], want_source[name]), name

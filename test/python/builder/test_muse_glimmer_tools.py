# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The Muse Glimmer package tools (tools/python/muse_glimmer): the settings both builders write and keep, and the
validator that runs a package's decoder directly with ONNX Runtime."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import onnx
import pytest

torch = pytest.importorskip("torch")
save_file = pytest.importorskip("safetensors.torch").save_file

TOOLS = Path(__file__).resolve().parents[3] / "tools" / "python" / "muse_glimmer"
TAPS = [1, 13, 25, 37, 49]
TREE_DEFAULTS = {"tree_budget": 15, "supertree_width": 12, "tree_depth_bonus": 0.0, "tree_tail_temperature": 0.5}


@pytest.fixture
def tool(monkeypatch):
    """Imports a script of the tool directory by its bare name, the way the scripts import each other."""
    names = [path.stem for path in TOOLS.glob("*.py")]
    monkeypatch.syspath_prepend(str(TOOLS))
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield importlib.import_module
    for name in names:
        sys.modules.pop(name, None)


def _drafter_info(**fields):
    """What build_dflash2() returns and the recipe records."""
    return {
        "filename": "dflash2.onnx",
        "num_hidden_layers": 5,
        "num_key_value_heads": 8,
        "head_size": 128,
        "block_size": 16,
        "num_draft_tokens": 15,
        "selector_top_k": 16,
        "mask_token_id": 201818,
        "sliding_window": 2048,
        "target_layer_ids": TAPS,
        "intermediate_size": 19968,
        "shared_initializers": [],
        **fields,
    }


def _run(module, monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", [module.__name__, *map(str, argv)])
    module.main()


def _config(package):
    return json.loads((package / "genai_config.json").read_text())


def _batching(config):
    """The dynamic_batching section with the large-GPU profile applied, and that profile's prefill chunk."""
    overlay = config["runtime_profiles"][0]["overlay"]
    chunk = overlay.get("search", config["search"])["chunk_size"]
    return {**config["engine"]["dynamic_batching"], **overlay["engine"]["dynamic_batching"], "chunk_size": chunk}


@pytest.fixture
def build(tool, monkeypatch, tmp_path):
    """Runs build_package.py --dflash2 without a checkpoint: it writes the package's metadata and one-node graphs."""
    build_package, build_dflash2 = tool("build_package"), tool("build_dflash2")

    class Builder:
        def __init__(self, _model, out, _recipe, max_layers):
            self.out, self.num_layers, self.stats = out, max_layers or build_package.LAYERS, {"embedding_cpu": 0}

        def build(self):
            helper = onnx.helper
            rows = helper.make_tensor_value_info("inputs_embeds", onnx.TensorProto.FLOAT, ["num_tokens", 8])
            attention = helper.make_node("PagedAttention", ["inputs_embeds"], ["y"], "attn", domain="com.microsoft")
            output = helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, ["num_tokens", 8])
            onnx.save(helper.make_model(helper.make_graph([attention], "g", [rows], [output])), self.out / "model.onnx")
            for name in ("model.onnx.data", "embedding.onnx", "embedding.onnx.data"):
                (self.out / name).write_text(name)

        def build_embedding(self):
            pass

    def write_tokenizer(_model, out):
        for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
            (out / name).write_text(name)

    def run(*argv, name="source", info=None):
        info = info or _drafter_info()

        def export(package, *_args):
            for suffix in ("", ".data"):
                (package / f"{info['filename']}{suffix}").write_text(info["filename"] + suffix)
            return info

        monkeypatch.setattr(build_dflash2, "build_dflash2", export)
        checkpoint = tmp_path / "drafter"
        checkpoint.mkdir(exist_ok=True)
        selector = {"bigram_selector": {}} if "ubtree" in info else {}
        (checkpoint / "config.json").write_text(json.dumps({"dflash_config": {"target_layer_ids": TAPS, **selector}}))
        _run(build_package, monkeypatch, "--out", tmp_path / name, "--dflash2", checkpoint, *argv)
        return tmp_path / name

    monkeypatch.setattr(build_package, "GlimmerBuilder", Builder)
    monkeypatch.setattr(build_package, "write_tokenizer", write_tokenizer)
    return run


NONDEFAULT = ("--max-batch-size", 2, "--kv-requests", 1, "--max-scheduled-tokens", 2048, "--max-verify-rows", 8)


@pytest.mark.parametrize("recorded", [True, False], ids=["recorded", "from-the-config"])
def test_config_only_keeps_the_settings_of_the_package(build, tool, monkeypatch, recorded):
    package = build(*NONDEFAULT)
    built = _config(package)
    one_context = 262144 // 128 + 2
    batching = _batching(built)
    assert (batching["max_batch_size"], batching["max_scheduled_tokens"], batching["chunk_size"]) == (2, 2048, 2048)
    assert one_context < batching["num_blocks"] < 2 * one_context
    assert built["model"]["dflash2"]["max_verify_rows"] == 8

    if not recorded:  # a package from before build_recipe.json recorded the settings
        recipe = json.loads((package / "build_recipe.json").read_text())
        del recipe["engine"]
        (package / "build_recipe.json").write_text(json.dumps(recipe))
    build_package = tool("build_package")
    _run(build_package, monkeypatch, "--out", package, "--config-only")
    assert _config(package) == built

    # An explicit option replaces its own setting only, and stays for the next run.
    _run(build_package, monkeypatch, "--out", package, "--config-only", "--max-batch-size", 4)
    changed = _config(package)
    batching = _batching(changed)
    assert (batching["max_batch_size"], batching["max_scheduled_tokens"]) == (4, 2048)
    assert one_context < batching["num_blocks"] < 2 * one_context
    assert changed["model"] == built["model"]
    _run(build_package, monkeypatch, "--out", package, "--config-only")
    assert _config(package) == changed


def test_config_only_rejects_a_pool_it_cannot_reproduce(build, tool, monkeypatch):
    package = build(*NONDEFAULT)
    recipe = json.loads((package / "build_recipe.json").read_text())
    del recipe["engine"]
    (package / "build_recipe.json").write_text(json.dumps(recipe))
    config = _config(package)
    config["runtime_profiles"][0]["overlay"]["engine"]["dynamic_batching"]["num_blocks"] -= 1
    (package / "genai_config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="not a pool of whole contexts"):
        _run(tool("build_package"), monkeypatch, "--out", package, "--config-only")
    assert _config(package) == config


def test_a_derived_tree_package_keeps_the_settings_of_its_source(build, tool, monkeypatch, tmp_path):
    source, tree, narrow = build(*NONDEFAULT), tmp_path / "tree", tmp_path / "narrow"
    derive = tool("build_ubtree_package")
    _run(derive, monkeypatch, "--source", source, "--out", tree, "--tree-budget", 7, "--tail-temperature", 0.5)
    config = _config(tree)
    assert _batching(config) == _batching(_config(source))
    drafter = config["model"]["dflash2"]
    assert (drafter["tree_budget"], drafter["tree_tail_temperature"], drafter["max_verify_rows"]) == (7, 0.5, 8)
    _run(tool("build_package"), monkeypatch, "--out", tree, "--config-only")
    assert _config(tree) == config

    _run(derive, monkeypatch, "--source", tree, "--out", narrow, "--tree-budget", 3)
    assert _config(narrow)["model"]["dflash2"] == {**drafter, "tree_budget": 3}


def test_a_ubtree_source_keeps_its_own_drafter(build, tool, monkeypatch, tmp_path):
    source = build(info=_drafter_info(filename="ubtree.onnx", ubtree=TREE_DEFAULTS))
    out = tmp_path / "tree"
    _run(tool("build_ubtree_package"), monkeypatch, "--source", source, "--out", out, "--adaptive-tree-budget", 0)
    assert _config(out)["model"]["dflash2"]["filename"] == "ubtree.onnx"
    for name in ("ubtree.onnx", "ubtree.onnx.data"):
        assert (out / name).samefile(source / name)
    assert not (out / "dflash2.onnx").exists()


def test_a_tree_needs_a_verify_row_per_node_and_one_for_its_anchor(build, tool, monkeypatch, tmp_path):
    source, out = build(), tmp_path / "tree"
    derive = tool("build_ubtree_package")
    with pytest.raises(ValueError, match="--max-verify-rows 32"):
        _run(derive, monkeypatch, "--source", source, "--out", out, "--tree-budget", 31)
    assert not out.exists()

    _run(derive, monkeypatch, "--source", source, "--out", out, "--tree-budget", 31, "--max-verify-rows", 32)
    config = _config(out)
    drafter = config["model"]["dflash2"]
    assert (drafter["tree_budget"], drafter["max_verify_rows"]) == (31, 32)
    assert config["speculative"]["max_draft_tokens"] == 31


def test_an_incomplete_source_leaves_no_partial_package(build, tool, monkeypatch, tmp_path):
    source, out = build(), tmp_path / "tree"
    (source / "dflash2.onnx.data").unlink()
    with pytest.raises(FileNotFoundError, match=r"dflash2\.onnx\.data"):
        _run(tool("build_ubtree_package"), monkeypatch, "--source", source, "--out", out)
    assert not out.exists()


# The dimensions of a decoder that build_package.py builds in the tests, and its random weights.
TINY = {"HIDDEN": 64, "INTER": 64, "HEADS": 2, "KV_HEADS": 1, "HEAD": 32, "VOCAB": 128}
TINY_ROWS = {"k_proj": 32, "v_proj": 32, "lm_head": 128, "embed_tokens": 128}


class TinyCheckpoint:
    def __init__(self, _model_dir):
        self.tensors = {}

    def get(self, name):
        if name not in self.tensors:
            rows = TINY_ROWS.get(name.split(".")[-2], 64)
            shape = (64,) if "norm" in name else (rows, 64)
            generator = torch.Generator().manual_seed(sum(name.encode()))
            tensor = torch.randn(shape, generator=generator) / 8 + ("norm" in name)
            self.tensors[name] = tensor.to(torch.bfloat16)
        return self.tensors[name]

    def layer(self, i, suffix):
        return self.get(f"model.language_model.layers.{i}.{suffix}")


@pytest.fixture
def tiny_decoder(tool, monkeypatch, tmp_path):
    """Builds a decoder package of TINY dimensions with four layers: three with a sliding window and a global one."""
    build_package = tool("build_package")
    for name, value in TINY.items():
        monkeypatch.setattr(build_package, name, value)
    monkeypatch.setattr(build_package, "open_checkpoint", TinyCheckpoint)

    def build(name, **recipe):
        out = tmp_path / name
        out.mkdir()
        recipe = build_package.Recipe(context_length=4096, **recipe)
        builder = build_package.GlimmerBuilder(None, out, recipe, max_layers=4)
        builder.build()
        builder.build_embedding()
        build_package.write_genai_config(out, recipe, 128, build_package.EngineSettings(), 4)
        return out

    return build


# ---------------------------------------------------------------------------------------------
# The weights that the parity scripts read from a package
# ---------------------------------------------------------------------------------------------

LAYER_ROWS = {
    **{f"self_attn.{name}_proj": rows for name, rows in (("q", 64), ("k", 32), ("v", 32), ("gate", 64), ("o", 64))},
    **dict.fromkeys(("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"), 64),
}


@pytest.mark.parametrize("bits", [4, 8])
def test_unpacking_inverts_the_sm80_layout(tool, bits):
    tool("onnx_graph")  # puts the model builder's quantization package on the import path
    quant_utils = tool("quant_utils")
    n, k = 128, 192
    codes = torch.randint(0, 256, (n, k // 32, 4 * bits), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    packed = quant_utils.prepack_sm80(codes, n, k, bits)
    assert not torch.equal(packed, codes)
    assert torch.equal(quant_utils.unpack_sm80(packed, n, k, bits), codes)


def test_prepacked_fp4_codes_have_the_order_of_the_operator(tool):
    """weight_prepacked=1 of MatMulBlockQuantizedFp4Weight: runs of 64 bytes from four columns alternate, and so do the 2-bit
    fields of the two halves of every 32-bit word."""
    n, k = 16, 384
    codes = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=torch.Generator().manual_seed(0)).numpy()
    prepacked = tool("quant_utils").prepack_fp4(torch.from_numpy(codes)).numpy().tobytes()
    assert len(prepacked) == codes.size
    for column in range(n):
        for word in range(k // 8):
            plain = int.from_bytes(codes[column, 4 * word : 4 * word + 4].tobytes(), "little")
            fields = [plain >> 2 * i & 3 for i in range(16)]
            want = sum(fields[i] << 4 * i | fields[i + 8] << 4 * i + 2 for i in range(8))
            run, offset = divmod(word, 16)
            at = 4 * (64 * (column // 4 * (k // 128) + run) + 16 * (column % 4) + offset)
            assert int.from_bytes(prepacked[at : at + 4], "little") == want


@pytest.mark.parametrize("recipe", [{}, {"fused_swiglu": True}, {"packed_gate": False}, {"attn_qkv": 16, "mlp_up": 8}])
def test_every_module_gets_the_weight_that_its_projection_applies(tiny_decoder, tool, recipe):
    package, reader = tiny_decoder("package", **recipe), tool("package_weights")
    fake_quant, bits = tool("quant_utils").fake_quant, {**recipe}
    groups = tool("pytorch_ref").LAYER_LINEARS
    graph = reader.GraphWeights(package / "model.onnx")
    weights = dict(reader.module_weights(graph, "/model/layers.2/", reader.DECODER_PROJECTIONS, LAYER_ROWS))
    assert weights.keys() == LAYER_ROWS.keys()
    checkpoint = TinyCheckpoint(None)
    for module, weight in weights.items():
        expected = fake_quant(checkpoint.layer(2, f"{module}.weight"), bits.get(groups[module], 4))
        assert torch.equal(weight, expected), module


def test_parity_uses_stored_codes_with_migrated_scales_and_a_gptq_head(tiny_decoder, tool, monkeypatch, tmp_path):
    quant_utils, build_package = tool("quant_utils"), tool("build_package")
    generator = torch.Generator().manual_seed(1)
    head = {
        "qweight": torch.randint(0, 256, (TINY["VOCAB"], 32), dtype=torch.uint8, generator=generator),
        "scales": (torch.rand(TINY["VOCAB"], 2, generator=generator) + 0.5).to(torch.float16),
    }
    save_file(head, str(tmp_path / "head.safetensors"))
    short_scales = quant_utils.short_scales
    with monkeypatch.context() as before_short_scales:
        for module in (quant_utils, build_package):
            before_short_scales.setattr(module, "short_scales", lambda scales: scales)
        old = tiny_decoder("old", lm_head_codes=str(tmp_path / "head.safetensors"), lm_head=4)
        weight = TinyCheckpoint(None).layer(0, "self_attn.q_proj.weight")
        codes, scales = quant_utils.quantize_blockwise(weight, 4, 32)
    migrated = tmp_path / "migrated"
    migrated.mkdir()
    (migrated / "model.onnx").write_bytes((old / "model.onnx").read_bytes())
    changed = tool("build_ubtree_package").shorten_scales(
        old / "model.onnx", old / "model.onnx.data", migrated / "model.onnx.data"
    )
    assert changed > 0

    reader = tool("package_weights")
    for package, rounded in ((old, lambda scales: scales), (migrated, short_scales)):
        graph = reader.GraphWeights(package / "model.onnx")
        weights = dict(reader.module_weights(graph, "/model/layers.0/", reader.DECODER_PROJECTIONS, LAYER_ROWS))
        expected = quant_utils.dequantize_blockwise(codes, rounded(scales), 4).to(torch.bfloat16)
        assert torch.equal(weights["self_attn.q_proj"], expected)
        assert not torch.equal(expected, quant_utils.fake_quant(weight, 4))  # new codes for the rounded scales
        lm_head = graph.weight("lm_head")
        head_codes = head["qweight"].reshape(TINY["VOCAB"], 2, 16)
        assert lm_head.dtype == torch.float16  # the type of the head's activations
        assert torch.equal(
            lm_head, quant_utils.dequantize_blockwise(head_codes, rounded(head["scales"]), 4).to(torch.float16)
        )


def test_parity_rounds_the_kv_cache_with_the_scales_of_the_package(tiny_decoder, tool, tmp_path):
    k_scales = [[0.01 * (1 + i) for i in range(32)] for _ in range(4)]
    v_scales = [[0.02 * (1 + i) for i in range(32)] for _ in range(4)]
    calibration = {"layer_ids": [0, 1, 2, 3], "scales": {"k_scales": k_scales, "v_scales": v_scales}}
    (tmp_path / "scales.json").write_text(json.dumps(calibration))
    reader = tool("package_weights")
    bf16 = reader.GraphWeights(tiny_decoder("bf16") / "model.onnx")
    assert reader.kv_cache_scales(bf16, 0) is None
    int8 = tiny_decoder("int8", kv_cache="int8", kv_scales=str(tmp_path / "scales.json"))
    k_scale, v_scale, bits = reader.kv_cache_scales(reader.GraphWeights(int8 / "model.onnx"), 3)
    assert (k_scale.shape, v_scale.shape, bits) == ((1, 1, 32), (1, 1, 32), 8)
    assert k_scale.flatten().tolist() == pytest.approx(k_scales[3])
    assert v_scale.flatten().tolist() == pytest.approx(v_scales[3])
    steps = torch.tensor([1.4, -2.6, 500.0, -500.0])
    stored = reader.round_to_cache(steps[:, None, None, None] * k_scale, k_scale, bits) / k_scale
    assert stored[..., 0].flatten().tolist() == pytest.approx([1.0, -3.0, 127.0, -128.0])


# ---------------------------------------------------------------------------------------------
# Runtime profile and FP8 prefill of a measurement
# ---------------------------------------------------------------------------------------------

FP8 = "ep.cuda.matmul_nbits_fp8_prefill"


@pytest.mark.parametrize(
    ("profile", "fp8", "expected"),
    [
        (None, None, ("none", "0", 4096)),
        (None, True, ("none", "1", 4096)),
        ("datacenter-gpu-120gb", None, ("datacenter-gpu-120gb", "1", 8192)),
        ("datacenter-gpu-120gb", False, ("datacenter-gpu-120gb", "0", 8192)),
    ],
)
def test_genai_runs_with_the_profile_and_fp8_switch_that_are_reported(build, tool, monkeypatch, profile, fp8, expected):
    package = build("--recipe", json.dumps({"fp8_prefill": True}))
    genai_tools = tool("genai_tools")
    overlays = []
    config = SimpleNamespace(overlay=lambda text: overlays.append(json.loads(text)))
    og = SimpleNamespace(Config=lambda _path: config, Model=lambda cfg: cfg, Engine=lambda model: model)
    monkeypatch.setattr(genai_tools, "load_genai", lambda: og)
    monkeypatch.setenv("ORTGENAI_ENABLE_RUNTIME_PROFILE", "")

    one_slot = {"engine": {"dynamic_batching": {"max_batch_size": 1}}}
    engine = genai_tools.GenAIEngine(package, one_slot, True, profile, fp8)
    assert engine.settings == dict(zip(("runtime_profile", FP8, "chunk_size"), expected, strict=True))
    effective = genai_tools.merged(_config(package), *overlays)
    batching = effective["engine"]["dynamic_batching"]
    assert effective["model"]["decoder"]["session_options"].get(FP8, "0") == expected[1]
    assert (batching["max_batch_size"], batching["max_scheduled_tokens"]) == (1, expected[2])
    assert effective["search"]["chunk_size"] == expected[2]
    # GenAI would apply a profile that it selects itself after the overlay.
    assert os.environ["ORTGENAI_ENABLE_RUNTIME_PROFILE"] == "none"


def test_an_fp8_measurement_needs_a_chunk_that_reaches_the_fp8_kernels(tool):
    genai_tools = tool("genai_tools")
    settings = genai_tools.prompt_settings("none", {FP8: "1"}, 4096)
    genai_tools.check_fp8_rows(settings, 512)
    for prompt, chunk in ((511, 4096), (8192, 256)):
        with pytest.raises(ValueError, match="starts at prompt chunks of 512 rows"):
            genai_tools.check_fp8_rows({**settings, "chunk_size": chunk}, prompt)


# ---------------------------------------------------------------------------------------------
# The direct ONNX Runtime runner
# ---------------------------------------------------------------------------------------------


def test_the_direct_runner_binds_every_input_of_a_tree_decoder(tool, monkeypatch):
    pytest.importorskip("onnxruntime")
    runner_type = tool("ort_runner").OrtGlimmer
    inputs = {
        "inputs_embeds",
        "cumulative_sequence_lengths",
        "past_sequence_lengths",
        "block_table",
        "block_table_windowed",
        "attention_metadata",
        "logits_indices",
        "tree_parent_ids",
    }
    bound = {}

    def bind(_runner, _io, name, value, output=False):
        bound[name] = value

    binding = SimpleNamespace(bind_cpu_input=lambda name, value: bind(None, None, name, value))
    runner = object.__new__(runner_type)
    vars(runner).update(
        inputs=dict.fromkeys(inputs),
        outputs={"logits": SimpleNamespace(shape=["num_logits", 8], type="tensor(float)")},
        sess=SimpleNamespace(io_binding=lambda: binding, run_with_iobinding=lambda _io: None),
        embed=lambda ids: torch.zeros(len(ids), 4),
        device=torch.device("cpu"),
        table=None,
        table_windowed=None,
        state={},
        window=0,
        max_tokens=16,
        past=0,
    )
    monkeypatch.setattr(runner_type, "_bind", bind)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    runner.forward([5, 6, 7])
    assert bound.keys() == inputs | {"logits"}
    assert bound["tree_parent_ids"].tolist() == [-2, -2, -2]


REFERENCE = """
import json, sys
from ort_runner import OrtGlimmer
from safetensors.torch import save_file
package, ref = sys.argv[1:]
ids = json.load(open(f"{ref}/corpus.json"))["prose"]
save_file({"logits": OrtGlimmer(package, max_tokens=len(ids), chunk=512).prefill(ids).cpu()}, f"{ref}/prose.safetensors")
"""


def test_a_reference_can_hold_the_scored_rows_only(tool, tmp_path):
    kld = tool("kld")
    logits = torch.arange(12.0).reshape(4, 3)
    save_file({"logits": logits}, str(tmp_path / "all.safetensors"))
    save_file({"logits": logits}, str(tmp_path / "last.safetensors"), metadata={"first_row": "100"})
    assert torch.equal(kld.load_ref(tmp_path, "all", 1), logits[1:])
    assert torch.equal(kld.load_ref(tmp_path, "last", 101), logits[1:])
    with pytest.raises(ValueError, match="starts at row 100"):
        kld.load_ref(tmp_path, "last", 99)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_the_kld_validator_runs_on_a_tree_package(tiny_decoder, tmp_path):
    """`kld.py eval` on a tree package with the FP8 prefill off and on, against the logits of the same decoder without the
    tree input."""
    pytest.importorskip("onnxruntime")
    packages = {tree: tiny_decoder(f"tree-{tree}", tree=tree) for tree in (False, True)}
    ref = tmp_path / "ref"
    ref.mkdir()
    (ref / "corpus.json").write_text(json.dumps({"prose": [(7 * i) % 128 for i in range(520)]}))
    (ref / "score_from.json").write_text("{}")

    def run(*command):
        command = [sys.executable, *map(str, command)]
        return subprocess.run(command, cwd=TOOLS, capture_output=True, text=True, check=False)

    result = run("-c", REFERENCE, packages[False], ref)
    if any(reason in result.stderr for reason in ("SandwichNorm", "plugin EP library", "plugin device not found")):
        pytest.skip("needs an ONNX Runtime with the CUDA plugin EP and SandwichNorm")
    assert result.returncode == 0, result.stdout + result.stderr
    kld = {}
    for fp8, option in (("off", "0"), ("on", "1")):
        report = tmp_path / f"fp8-{fp8}.json"
        result = run(
            *("kld.py", "eval", "--onnx", packages[True], "--ref", ref, "--save", report),
            *("--chunk", 512, "--decode-rows", 8, "--fp8-prefill", fp8),
        )
        assert result.returncode == 0, result.stdout + result.stderr
        settings = {"runtime_profile": "none", FP8: option, "chunk_size": 512}
        assert json.loads(result.stdout.splitlines()[0]) == settings
        report = json.loads(report.read_text())
        assert (report["settings"], report["overall"]["num_tokens"]) == (settings, 520)
        assert (report["overall:prompt"]["num_tokens"], report["overall:decode"]["num_tokens"]) == (512, 8)
        kld[fp8] = report["overall"]["mean_kld"]
    # The short last chunk takes another kernel with the tree input, which moves its logits a little. Chunks whose rows do
    # not attend to each other score 0.03.
    assert abs(kld["off"]) < 1e-4
    if torch.cuda.get_device_capability() == (9, 0):
        assert kld["on"] > 10 * abs(kld["off"])  # E4M3 rounding: the 512-row chunk ran on the FP8 kernels


def test_nvfp4_and_int4_quantized_prompts_config(tool, tmp_path):
    """NVFP4 packages enable FP4 prefill + INT8 prompt attention in base config (and W8A8 on the drafter); INT4 packages
    put W8A8 + INT8 prompt attention + full 15-node tree into the consumer-gpu-32gb profile."""
    build_package = tool("build_package")
    settings = build_package.EngineSettings()
    drafter = _drafter_info(filename="ubtree.onnx")
    kv_scales = tmp_path / "kv.json"
    kv_scales.write_text("{}")

    nvfp4_dir = tmp_path / "nvfp4"
    nvfp4_dir.mkdir()
    nvfp4_recipe = build_package.Recipe(kv_cache="int8", kv_scales=str(kv_scales), tree=True, quantized_prompts=True)
    nvfp4_drafter = {**drafter, "tree_overrides": tool("build_dflash2").NVFP4_TREE}
    build_package.write_genai_config(
        nvfp4_dir,
        nvfp4_recipe,
        128,
        build_package.EngineSettings(max_verify_rows=32),
        build_package.LAYERS,
        nvfp4_drafter,
        nvfp4=True,
    )
    nvfp4_cfg = _config(nvfp4_dir)
    dec_opts = nvfp4_cfg["model"]["decoder"]["session_options"]
    dft_opts = nvfp4_cfg["model"]["dflash2"]["session_options"]
    assert dec_opts["ep.cuda.matmul_fp4_w4a4_prefill"] == "1"
    assert dec_opts["ep.cuda.paged_attention_int8_prefill"] == "1"
    assert "ep.cuda.paged_attention_int8_prefill" not in dft_opts
    assert dft_opts["ep.cuda.matmul_nbits_w8a8_prefill"] == "2"
    assert nvfp4_cfg["model"]["dflash2"]["tree_budget"] == 31
    assert nvfp4_cfg["model"]["dflash2"]["copy_min_match"] == 12
    assert all(p["id"] != "consumer-gpu-32gb" for p in nvfp4_cfg.get("runtime_profiles", []))

    int4_dir = tmp_path / "int4"
    int4_dir.mkdir()
    int4_recipe = build_package.Recipe(kv_cache="int8", kv_scales=str(kv_scales), tree=True, quantized_prompts=True)
    build_package.write_genai_config(int4_dir, int4_recipe, 128, settings, build_package.LAYERS, drafter, nvfp4=False)
    int4_cfg = _config(int4_dir)
    consumer = next(p for p in int4_cfg["runtime_profiles"] if p["id"] == "consumer-gpu-32gb")
    c_dec = consumer["overlay"]["model"]["decoder"]["session_options"]
    c_dft = consumer["overlay"]["model"]["dflash2"]
    assert c_dec["ep.cuda.matmul_nbits_w8a8_prefill"] == "2"
    assert c_dec["ep.cuda.paged_attention_int8_prefill"] == "1"
    assert c_dft["session_options"]["ep.cuda.matmul_nbits_w8a8_prefill"] == "2"
    assert c_dft["adaptive_tree_budget"] == 0


def test_connect_encoded_activations_wires_norm_and_attention_to_nvfp4(tool):
    """connect_encoded_activations wires SandwichNorm and PagedAttention encoded outputs to NVFP4 consumers."""
    build_package = tool("build_package")
    helper = onnx.helper
    norm = helper.make_node("SandwichNorm", ["x", "", "s"], ["norm_out"], domain="com.microsoft")
    mlp = helper.make_node(
        "GatedMlpBlockQuantizedFp4Weight",
        ["norm_out", "gw", "gs", "gts", "g_in_scale", "dw", "ds", "dts", "d_in_scale"],
        ["mlp_out"],
        domain="com.microsoft",
    )
    attn = helper.make_node("PagedAttention", ["q", "k", "v"], ["attn_out"], domain="com.microsoft")
    oproj = helper.make_node(
        "MatMulBlockQuantizedFp4Weight",
        ["attn_out", "ow", "os", "ots", "o_in_scale"],
        ["o_out"],
        domain="com.microsoft",
    )
    builder = object.__new__(build_package.GlimmerBuilder)
    builder.g = SimpleNamespace(nodes=[norm, mlp, attn, oproj])
    builder.recipe = build_package.Recipe(decode_terms=2)
    builder.connect_encoded_activations()

    assert norm.input[4] == "g_in_scale"
    assert norm.output[2] == "norm_out_encoded"
    assert mlp.input[9] == "norm_out_encoded"
    assert {a.name: a.i for a in norm.attribute}["terms"] == 2
    assert attn.input[25] == "o_in_scale"
    assert attn.output[5] == "attn_out_encoded"
    assert oproj.input[6] == "attn_out_encoded"
    assert {a.name: a.i for a in attn.attribute}["terms"] == 2

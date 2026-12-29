# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The Muse Glimmer package tools (tools/python/muse_glimmer): the settings both builders write and keep, and the
validator that runs a package's decoder directly with ONNX Runtime."""

from __future__ import annotations

import importlib
import json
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


REFERENCE = """
import json, sys
from ort_runner import OrtGlimmer
from safetensors.torch import save_file
package, ref = sys.argv[1:]
ids = json.load(open(f"{ref}/corpus.json"))["prose"]
save_file({"logits": OrtGlimmer(package, max_tokens=len(ids), chunk=64).prefill(ids).cpu()}, f"{ref}/prose.safetensors")
"""


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_the_kld_validator_runs_on_a_tree_package(tool, monkeypatch, tmp_path):
    """`kld.py eval` on a tree package, against the logits of the same decoder without the tree input."""
    pytest.importorskip("onnxruntime")
    build_package = tool("build_package")
    for name, value in TINY.items():
        monkeypatch.setattr(build_package, name, value)
    monkeypatch.setattr(build_package, "open_checkpoint", TinyCheckpoint)
    packages = {}
    for tree in (False, True):
        out = packages[tree] = tmp_path / f"tree-{tree}"
        out.mkdir()
        recipe = build_package.Recipe(tree=tree, context_length=4096)
        # Three sliding-window layers and a global one.
        builder = build_package.GlimmerBuilder(None, out, recipe, max_layers=4)
        builder.build()
        builder.build_embedding()
        build_package.write_genai_config(out, recipe, 128, build_package.EngineSettings(), 4)

    ref = tmp_path / "ref"
    ref.mkdir()
    (ref / "corpus.json").write_text(json.dumps({"prose": [(7 * i) % 128 for i in range(200)]}))
    (ref / "score_from.json").write_text("{}")

    def run(*command):
        command = [sys.executable, *map(str, command)]
        return subprocess.run(command, cwd=TOOLS, capture_output=True, text=True, check=False)

    result = run("-c", REFERENCE, packages[False], ref)
    if any(reason in result.stderr for reason in ("SandwichNorm", "plugin EP library", "plugin device not found")):
        pytest.skip("needs an ONNX Runtime with the CUDA plugin EP and SandwichNorm")
    assert result.returncode == 0, result.stdout + result.stderr
    report = tmp_path / "report.json"
    result = run("kld.py", "eval", "--onnx", packages[True], "--ref", ref, "--chunk", 64, "--save", report)
    assert result.returncode == 0, result.stdout + result.stderr
    overall = json.loads(report.read_text())["overall"]
    assert overall["num_tokens"] == 200
    # The short last chunk takes another kernel with the tree input, which moves its logits a little. Chunks whose rows do
    # not attend to each other score 0.03.
    assert abs(overall["mean_kld"]) < 1e-4

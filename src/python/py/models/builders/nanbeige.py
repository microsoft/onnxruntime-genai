# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.  See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------
from collections.abc import Mapping

import torch

from .llama import LlamaModel


class NanbeigeModel(LlamaModel):
    """Builder for looped NanbeigeForCausalLM models (e.g. Nanbeige4.3-3B).

    Runs ``num_physical_layers`` decoder blocks ``num_loops`` times with
    independent KV caches per logical layer while sharing weight initializers
    across loops. When ``skip_loop_final_norm`` is false, applies ``model.norm``
    at the end of each loop pass.
    """

    def __init__(self, config, io_dtype, onnx_dtype, ep, cache_dir, extra_options):
        text_config = getattr(config, "text_config", None)

        def get_cfg(attr, default=None):
            if isinstance(text_config, Mapping) and attr in text_config:
                return text_config[attr]
            if text_config is not None and hasattr(text_config, attr):
                return getattr(text_config, attr)
            if hasattr(config, attr):
                return getattr(config, attr)
            return default

        self.num_physical_layers = get_cfg("num_hidden_layers")
        self.num_loops = max(1, int(get_cfg("num_loops", 1) or 1))
        self.skip_loop_final_norm = bool(get_cfg("skip_loop_final_norm", False))
        self.loop_state = None

        if self.num_loops > 1 and "num_hidden_layers" in extra_options:
            raise ValueError("extra_options['num_hidden_layers'] is not supported for looped Nanbeige models.")

        # Expand num_hidden_layers (and explicit per-layer layer_types, if present)
        # during base initialization so KV cache I/O and genai_config.json use the
        # unrolled logical layer count.
        had_num_layers = hasattr(config, "num_hidden_layers")
        orig_config_num_layers = getattr(config, "num_hidden_layers", None)
        had_layer_types = hasattr(config, "layer_types")
        orig_config_layer_types = getattr(config, "layer_types", None)
        orig_layer_types = get_cfg("layer_types")

        config.num_hidden_layers = self.num_physical_layers * self.num_loops
        if isinstance(orig_layer_types, list) and len(orig_layer_types) == self.num_physical_layers:
            config.layer_types = orig_layer_types * self.num_loops
        try:
            super().__init__(config, io_dtype, onnx_dtype, ep, cache_dir, extra_options)
        finally:
            if had_num_layers:
                config.num_hidden_layers = orig_config_num_layers
            else:
                config.num_hidden_layers = self.num_physical_layers
            if had_layer_types:
                config.layer_types = orig_config_layer_types
            elif orig_layer_types is not None:
                config.layer_types = orig_layer_types
        self.model_type = "nanbeige"

    def get_quant_policy_key(self, initializer_name):
        for suffix in (".weight", ".input_1"):
            if initializer_name.endswith(suffix):
                stem = initializer_name[: -len(suffix)]
                break
        else:
            return None
        marker = f"layers.{self.layer_id}."
        if marker not in stem:
            return None
        prefix, rest = stem.split(marker, 1)
        node_name = f"/{prefix.replace('.', '/')}{marker[:-1]}/{rest.replace('.', '/')}"
        # During make_mlp_proj_fused, gate_up_proj's policy is copied from gate_proj right
        # after make_initializer runs; check both the fused node and its pre-fusion source.
        candidates = [node_name]
        if node_name.endswith("/mlp/gate_up_proj/MatMul"):
            candidates.append(node_name.replace("/mlp/gate_up_proj/MatMul", "/mlp/gate_proj/MatMul"))
        excluded = getattr(self, "quant_attrs", {}).get("nodes_to_exclude", ())
        placement = getattr(self, "int4_customized_weight_config", {})
        for cand in candidates:
            if cand in excluded:
                return ("exclude",)
            cfg = placement.get(cand)
            if cfg is not None:
                return tuple(sorted(cfg.items()))
        return ("default",)

    def make_initializer(self, tensor, /, name, *, to=None, raw=False):
        if self.loop_state is not None:
            phys_id, shared = self.loop_state
            if phys_id == "final_norm":
                canonical = f"model.norm.{name.rsplit('.', 1)[-1]}"
            else:
                base_name = name.replace(f"layers.{self.layer_id}.", f"layers.{phys_id}.")
                canonical = (base_name, self.get_quant_policy_key(name))
            if canonical in shared:
                shared_name = shared[canonical]
                # Only rebind if the earlier initializer survived intra-layer fusion
                # (e.g. make_mlp_proj_fused replaces gate_proj/up_proj with gate_up_proj).
                if shared_name in self.values and shared_name in self.model.graph.initializers:
                    self.values[name] = self.values[shared_name]
                    return
            super().make_initializer(tensor, name, to=to, raw=raw)
            shared[canonical] = name
            return
        super().make_initializer(tensor, name, to=to, raw=raw)

    def collect_model_modules(self):
        physical_layers = []
        final_norm = None
        lm_head = None
        for module in self.weights.modules():
            if (isinstance(module, torch.nn.Embedding) and module.weight.shape[0] == self.vocab_size) or (
                hasattr(self.weights, "embedding") and module == self.weights.embedding
            ):
                if not self.exclude_embeds:
                    self.make_embedding(module.weight)
                else:
                    if self.embed_attrs["emit_component"] or self.extra_options.get("dflash2_path"):
                        self.embedding_model = self.make_embedding_component(module.weight)
                    self.layernorm_attrs["root_input"] = "inputs_embeds"
                    self.layernorm_attrs["skip_input"] = "inputs_embeds"
            elif self.is_layer(module):
                physical_layers.append(module)
            elif self.has_final_norm(module, self.weights):
                final_norm = module
            elif self.has_lm_head(module):
                lm_head = module

        if len(physical_layers) != self.num_physical_layers:
            raise ValueError(
                f"Expected {self.num_physical_layers} physical decoder layers, found {len(physical_layers)}"
            )
        return physical_layers, final_norm, lm_head

    def make_loop_boundary_norm(self, loop_idx, final_norm, shared):
        is_last_loop = loop_idx == self.num_loops - 1
        if final_norm is None or (not is_last_loop and self.skip_loop_final_norm):
            return

        # Use location="final_norm" only on the last loop so prunes_hidden_rows()
        # does not slice hidden states before the next loop pass.
        self.loop_state = ("final_norm", shared)
        self.layernorm_attrs["last_layernorm"] = is_last_loop
        self.make_layernorm(
            self.layer_id,
            final_norm,
            skip=True,
            simple=self.layernorm_attrs["simple"],
            location="final_norm" if is_last_loop else f"loop_{loop_idx}_final_norm",
        )
        if not is_last_loop:
            next_input = self.layernorm_attrs["output_0"]
            self.layernorm_attrs["skip_input"] = next_input
            self.layernorm_attrs["root_input"] = next_input
            self.layernorm_attrs["first_layernorm"] = True
            # Next loop's layer 0 runs its input norm with skip=False, which does not
            # record an auxiliary tap in Model.make_layernorm; capture the normalized
            # residual stream entering that logical layer here.
            if self.layer_id in getattr(self, "aux_hidden_state_layers", ()):
                self.aux_hidden_state_taps[self.layer_id] = (next_input, self.values[next_input].dtype)

    def make_loop_pass(self, loop_idx, physical_layers, final_norm, shared):
        for phys_idx, layer in enumerate(physical_layers):
            self.loop_state = (phys_idx, shared)
            self.make_layer(self.layer_id, layer)
            self.layer_id += 1
        self.make_loop_boundary_norm(loop_idx, final_norm, shared)

    def make_model(self, input_path):
        if self.num_loops == 1:
            return super().make_model(input_path)

        self.make_inputs_and_outputs()
        self.weights = self.load_weights(input_path)
        self.make_preprocessing_nodes()

        physical_layers, final_norm, lm_head = self.collect_model_modules()

        shared = {}
        self.layer_id = 0
        try:
            for loop_idx in range(self.num_loops):
                self.make_loop_pass(loop_idx, physical_layers, final_norm, shared)
        finally:
            self.loop_state = None

        if lm_head is not None and not self.exclude_lm_head:
            self.make_lm_head(lm_head)

        self.make_aux_hidden_states()
        self.make_postprocessing_nodes()
        del self.weights

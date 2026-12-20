# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.  See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------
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
        self.num_physical_layers = config.num_hidden_layers
        self.num_loops = max(1, int(getattr(config, "num_loops", 1) or 1))
        self.skip_loop_final_norm = bool(getattr(config, "skip_loop_final_norm", False))
        self._loop_state = None

        if self.num_loops > 1 and "num_hidden_layers" in extra_options:
            raise ValueError("extra_options['num_hidden_layers'] is not supported for looped Nanbeige models.")

        # Expand num_hidden_layers (and explicit per-layer layer_types, if present)
        # during base initialization so KV cache I/O and genai_config.json use the
        # unrolled logical layer count.
        orig_num_layers = config.num_hidden_layers
        has_layer_types = hasattr(config, "layer_types")
        orig_layer_types = getattr(config, "layer_types", None)
        config.num_hidden_layers = self.num_physical_layers * self.num_loops
        if isinstance(orig_layer_types, list) and len(orig_layer_types) == self.num_physical_layers:
            config.layer_types = orig_layer_types * self.num_loops
        try:
            super().__init__(config, io_dtype, onnx_dtype, ep, cache_dir, extra_options)
        finally:
            config.num_hidden_layers = orig_num_layers
            if has_layer_types:
                config.layer_types = orig_layer_types
        self.model_type = "nanbeige"

    def make_initializer(self, tensor, /, name, *, to=None, raw=False):
        if self._loop_state is not None:
            loop_idx, phys_id, shared = self._loop_state
            canonical = (
                f"model.norm.{name.rsplit('.', 1)[-1]}"
                if phys_id == "final_norm"
                else name.replace(f"layers.{self.layer_id}.", f"layers.{phys_id}.")
            )
            if loop_idx > 0 and canonical in shared:
                shared_name = shared[canonical]
                # Only rebind if the loop-0 initializer survived intra-layer fusion
                # (e.g. make_mlp_proj_fused replaces gate_proj/up_proj with gate_up_proj).
                if shared_name in self.values and shared_name in self.model.graph.initializers:
                    self.values[name] = self.values[shared_name]
                    return
            super().make_initializer(tensor, name, to=to, raw=raw)
            if loop_idx == 0:
                shared[canonical] = name
            return
        super().make_initializer(tensor, name, to=to, raw=raw)

    def make_model(self, input_path):
        if self.num_loops == 1:
            return super().make_model(input_path)

        self.make_inputs_and_outputs()
        self.weights = self.load_weights(input_path)
        self.make_preprocessing_nodes()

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

        shared = {}
        self.layer_id = 0
        try:
            for loop_idx in range(self.num_loops):
                for phys_idx, layer in enumerate(physical_layers):
                    self._loop_state = (loop_idx, phys_idx, shared)
                    self.make_layer(self.layer_id, layer)
                    self.layer_id += 1
                is_last_loop = loop_idx == self.num_loops - 1
                if final_norm is not None and (is_last_loop or not self.skip_loop_final_norm):
                    # Use location="final_norm" only on the last loop so prunes_hidden_rows()
                    # does not slice hidden states before the next loop pass.
                    self._loop_state = (loop_idx, "final_norm", shared)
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
        finally:
            self._loop_state = None

        if lm_head is not None and not self.exclude_lm_head:
            self.make_lm_head(lm_head)

        self.make_aux_hidden_states()
        self.make_postprocessing_nodes()
        del self.weights

# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.  See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------
from .base import Model


class NanbeigeModel(Model):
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
        self._expanded_num_layers = self.num_physical_layers * self.num_loops

        # Expand num_hidden_layers during base initialization so KV cache I/O,
        # layer_types, and genai_config.json use the logical layer count.
        orig_num_layers = config.num_hidden_layers
        config.num_hidden_layers = self._expanded_num_layers
        try:
            super().__init__(config, io_dtype, onnx_dtype, ep, cache_dir, extra_options)
        finally:
            config.num_hidden_layers = orig_num_layers
        self.model_type = "nanbeige"

    def make_model(self, input_path):
        self.make_inputs_and_outputs()
        self.weights = self.load_weights(input_path)
        self.make_preprocessing_nodes()

        physical_layers = []
        final_norm = None
        lm_head = None
        for module in self.weights.modules():
            if (
                hasattr(self.weights, "model")
                and hasattr(self.weights.model, "embed_tokens")
                and module == self.weights.model.embed_tokens
            ):
                if not self.exclude_embeds:
                    self.make_embedding(module.weight)
                else:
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

        orig_make_initializer = self.make_initializer
        shared_initializers = {}
        current_phys_id = None
        current_loop_id = 0

        def make_shared_initializer(tensor, /, name, *, to=None, raw=False):
            if current_phys_id == "final_norm":
                canonical = f"model.norm.{name.rsplit('.', 1)[-1]}"
            elif current_phys_id is None:
                canonical = name
            else:
                canonical = name.replace(f"layers.{self.layer_id}.", f"layers.{current_phys_id}.")
            if current_loop_id > 0 and canonical in shared_initializers:
                shared_name = shared_initializers[canonical]
                # Only rebind if the loop-0 initializer survived intra-layer fusion
                # (e.g. make_mlp_proj_fused removes gate_proj/up_proj in favor of gate_up_proj).
                if shared_name in self.values and shared_name in self.model.graph.initializers:
                    self.values[name] = self.values[shared_name]
                    return
            orig_make_initializer(tensor, name, to=to, raw=raw)
            if current_loop_id == 0:
                shared_initializers[canonical] = name

        self.make_initializer = make_shared_initializer
        try:
            self.layer_id = 0
            for loop_idx in range(self.num_loops):
                current_loop_id = loop_idx
                for phys_idx, layer in enumerate(physical_layers):
                    current_phys_id = phys_idx
                    self.make_layer(self.layer_id, layer)
                    self.layer_id += 1
                is_last_loop = loop_idx == self.num_loops - 1
                if final_norm is not None and (is_last_loop or not self.skip_loop_final_norm):
                    # Use location="final_norm" only on the last loop so prunes_hidden_rows()
                    # does not slice hidden states before the next loop pass.
                    current_phys_id = "final_norm"
                    self.layernorm_attrs["last_layernorm"] = is_last_loop
                    self.make_layernorm(
                        self.layer_id,
                        final_norm,
                        skip=True,
                        simple=self.layernorm_attrs["simple"],
                        location="final_norm" if is_last_loop else f"loop_{loop_idx}_final_norm",
                    )
                    if not is_last_loop:
                        self.layernorm_attrs["skip_input"] = self.layernorm_attrs["output_0"]
                        self.layernorm_attrs["root_input"] = self.layernorm_attrs["output_0"]
                        self.layernorm_attrs["first_layernorm"] = True
        finally:
            self.make_initializer = orig_make_initializer

        if lm_head is not None and not self.exclude_lm_head:
            self.make_lm_head(lm_head)

        self.make_aux_hidden_states()
        self.make_postprocessing_nodes()
        del self.weights

# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import copy
import json
from pathlib import Path, PureWindowsPath

import onnx_ir as ir
from transformers import BartTokenizerFast, GenerationConfig

from ..base import Model
from .vision import Florence2Vision

try:
    from loaders.florence2 import load_florence2_image_config, load_florence2_weights
except ImportError:
    from ...loaders.florence2 import load_florence2_image_config, load_florence2_weights


class Florence2Component(Model):
    def __init__(self, config, io_dtype, onnx_dtype, ep, cache_dir, extra_options):
        self.text = copy.deepcopy(config.text_config)
        self.text._name_or_path = config._name_or_path
        self.text.architectures = config.architectures
        self.text.hidden_size = self.text.d_model
        self.text.intermediate_size = self.text.decoder_ffn_dim
        self.text.num_key_value_heads = self.text.decoder_attention_heads
        self.text.hidden_act = self.text.activation_function
        super().__init__(self.text, io_dtype, onnx_dtype, ep, cache_dir, extra_options)
        self.past_present_share_buffer = False

    def is_gqa_supported(self):
        return False

    def is_packed_attn_supported(self):
        return False

    def tensor_input(self, name, dtype, shape):
        self.graph.inputs.append(self.make_value(name, dtype, shape))

    def tensor_output(self, name, value, dtype, shape):
        self.graph.outputs.append(self.make_value(self.rename_value(value, name), dtype, shape))

    def make_op_name(self, op, name, *inputs, **attrs):
        output = f"{name}/output_0"
        self.make_node(op, inputs=inputs, outputs=[output], name=name, **attrs)
        return output

    def constant(self, value, dtype=ir.DataType.INT64):
        return f"/model/constants/{dtype.name}/{value}"

    def reshape(self, name, value, shape):
        return self.make_op_name("Reshape", name, value, self.constant(shape))

    def transpose(self, name, value, perm):
        return self.make_op_name("Transpose", name, value, perm=perm)

    def weight(self, name, tensor):
        if name not in self.values:
            self.make_initializer(tensor, name, to=self.io_dtype)
        return name

    def linear(self, name, weights, value):
        kernel = self.weight(f"{name}/Weight", weights.weight.T.contiguous())
        value = self.make_op_name("MatMul", f"{name}/MatMul", value, kernel)
        return self.make_op_name("Add", f"{name}/Add", value, self.weight(f"{name}/Bias", weights.bias))

    def norm(self, name, weights, value):
        return self.make_op_name(
            "LayerNormalization",
            name,
            value,
            self.weight(f"{name}/Weight", weights.weight),
            self.weight(f"{name}/Bias", weights.bias),
            epsilon=1e-5,
        )

    def mlp(self, name, weights, value):
        value = self.linear(f"{name}/fc1", weights.fc1, value)
        value = self.make_op_name("Gelu", f"{name}/Gelu", value)
        return self.linear(f"{name}/fc2", weights.fc2, value)

    def positions(self, name, value, axis, start=None):
        size = self.make_op_name("Shape", f"{name}/Shape", value, start=axis, end=axis + 1)
        size = self.make_op_name("Squeeze", f"{name}/Squeeze", size, self.constant([0]))
        if start is None:
            start = self.constant(0)
        else:
            size = self.make_op_name("Add", f"{name}/Limit", size, start)
        return self.make_op_name("Range", f"{name}/Range", start, size, self.constant(1))

    def source_mask(self, name, mask):
        mask = self.make_op_name("Unsqueeze", f"{name}/Unsqueeze", mask, self.constant([1, 2]))
        return self.make_op_name("Equal", f"{name}/IsMasked", mask, self.constant(0, ir.DataType.INT32))

    def embeddings(self, name, weights, value, positions):
        positions = self.make_op_name("Add", f"{name}/PositionOffset", positions, self.constant(2))
        positions = self.make_op_name(
            "Gather",
            f"{name}/PositionEmbedding",
            self.weight(f"{name}/PositionWeight", weights.positions.weight),
            positions,
            axis=0,
        )
        value = self.make_op_name("Add", f"{name}/EmbeddingSum", value, positions)
        return self.norm(f"{name}/EmbeddingNorm", weights.embedding_norm, value)

    def token_embeddings(self, name, weights, ids):
        return self.make_op_name("Gather", name, self.weight("TokenEmbeddingWeight", weights.weight), ids, axis=0)

    def project_heads(self, name, weights, value, heads):
        value = self.linear(name, weights, value)
        value = self.reshape(f"{name}/Heads", value, [1, -1, heads, self.hidden_size // heads])
        return self.transpose(f"{name}/Transpose", value, [0, 2, 1, 3])

    def attention(self, name, weights, hidden, key, value, heads, mask):
        query = self.project_heads(f"{name}/Q", weights.q_proj, hidden, heads)
        query = self.make_op_name(
            "Mul", f"{name}/Scale", query, self.constant((self.hidden_size // heads) ** -0.5, self.io_dtype)
        )
        key = self.transpose(f"{name}/KeyTranspose", key, [0, 1, 3, 2])
        scores = self.make_op_name("MatMul", f"{name}/Scores", query, key)
        scores = self.make_op_name("Where", f"{name}/Mask", mask, self.constant(-65504.0, self.io_dtype), scores)
        scores = self.make_op_name("Softmax", f"{name}/Softmax", scores, axis=-1)
        hidden = self.make_op_name("MatMul", f"{name}/Context", scores, value)
        hidden = self.transpose(f"{name}/Transpose", hidden, [0, 2, 1, 3])
        hidden = self.reshape(f"{name}/MergeHeads", hidden, [1, -1, self.hidden_size])
        return self.linear(f"{name}/Out", weights.o_proj, hidden)

    def residual_norm(self, name, weights, skip, value):
        value = self.make_op_name("Add", f"{name}/Residual", skip, value)
        return self.norm(f"{name}/Norm", weights, value)

    def finish_layer(self, name, weights, hidden):
        value = self.mlp(f"{name}/MLP", weights.mlp, hidden)
        return self.residual_norm(f"{name}/MLP", weights.mlp_norm, hidden, value)


class Florence2Encoder(Florence2Vision, Florence2Component):
    def __init__(self, config, io_dtype, onnx_dtype, ep, cache_dir, extra_options, image_size):
        super().__init__(config, io_dtype, onnx_dtype, ep, cache_dir, {**extra_options, "filename": "encoder.onnx"})
        self.vision = config.vision_config
        self.image_size = image_size
        self.feature_size = image_size
        for kernel, pad, stride in zip(
            self.vision.patch_size, self.vision.patch_padding, self.vision.patch_stride, strict=True
        ):
            self.feature_size = (self.feature_size + 2 * pad - kernel) // stride + 1
            if self.feature_size % self.vision.window_size:
                raise ValueError("Florence-2 expects the checkpoint's fixed image size and complete DaViT windows.")
        self.visual_tokens = 1 + self.feature_size**2

    def build(self, weights):
        self.tensor_input("pixel_values", self.io_dtype, [1, 3, self.image_size, self.image_size])
        self.tensor_input("encoder_input_ids", ir.DataType.INT32, [1, "prompt_length"])
        self.tensor_input("source_attention_mask", ir.DataType.INT32, [1, "prompt_length"])
        image = self.encode_image("pixel_values", weights.vision)
        text = self.token_embeddings("encoder/EmbedTokens", weights.token_embeddings, "encoder_input_ids")
        hidden = self.make_op_name("Concat", "encoder/ImageAndText", image, text, axis=1)
        hidden = self.embeddings("encoder", weights.encoder, hidden, self.positions("encoder/Positions", hidden, 1))
        mask = self.make_op_name(
            "Concat",
            "encoder/SourceMask",
            self.constant([[1] * self.visual_tokens], ir.DataType.INT32),
            "source_attention_mask",
            axis=1,
        )
        self.tensor_output("encoder_attention_mask", mask, ir.DataType.INT32, [1, "source_length"])
        mask = self.source_mask("encoder/Mask", "encoder_attention_mask")
        heads = self.text.encoder_attention_heads
        for i, layer in enumerate(weights.encoder.layers):
            name = f"encoder/layer_{i}"
            key = self.project_heads(f"{name}/K", layer.self_attn.k_proj, hidden, heads)
            value = self.project_heads(f"{name}/V", layer.self_attn.v_proj, hidden, heads)
            value = self.attention(f"{name}/Self", layer.self_attn, hidden, key, value, heads, mask)
            hidden = self.residual_norm(f"{name}/Self", layer.self_attn_norm, hidden, value)
            hidden = self.finish_layer(name, layer, hidden)
        for i, layer in enumerate(weights.decoder.layers):
            for kind, projection in (("key", layer.cross_attn.k_proj), ("value", layer.cross_attn.v_proj)):
                name = f"cross_present.{i}.{kind}"
                output = self.project_heads(name, projection, hidden, self.num_attn_heads)
                self.tensor_output(
                    name, output, self.io_dtype, [1, self.num_attn_heads, "source_length", self.head_size]
                )


class Florence2Model(Florence2Component):
    @classmethod
    def reject_adapter(cls, extra_options):
        if extra_options.get("adapter_path"):
            raise ValueError("Florence-2 does not support adapter_path; merge the adapter into the checkpoint first.")

    @classmethod
    def load_tokenizer(cls, source, extra_options, **kwargs):
        cls.reject_adapter(extra_options)
        tokenizer = BartTokenizerFast.from_pretrained(source, **kwargs)
        # The original Florence processor adds these tokens in this order to match the LM head.
        markers = ["<od>", "</od>", "<ocr>", "</ocr>"]
        markers.extend(f"<loc_{index}>" for index in range(1000))
        markers.extend(
            [
                "<cap>",
                "</cap>",
                "<ncap>",
                "</ncap>",
                "<dcap>",
                "</dcap>",
                "<grounding>",
                "</grounding>",
                "<seg>",
                "</seg>",
                "<sep>",
                "<region_cap>",
                "</region_cap>",
                "<region_to_desciption>",
                "</region_to_desciption>",
                "<proposal>",
                "</proposal>",
                "<poly>",
                "</poly>",
                "<and>",
            ]
        )
        tokenizer.add_tokens(markers, special_tokens=True)
        return tokenizer

    def __init__(self, config, io_dtype, onnx_dtype, ep, cache_dir, extra_options):
        self.reject_adapter(extra_options)
        if (ep, onnx_dtype) not in {
            ("cpu", ir.DataType.FLOAT),
            ("cuda", ir.DataType.FLOAT16),
            ("webgpu", ir.DataType.FLOAT),
            ("webgpu", ir.DataType.FLOAT16),
        }:
            raise ValueError("Florence-2 export supports CPU FP32, CUDA FP16, and WebGPU FP32 or FP16.")
        if io_dtype != onnx_dtype:
            raise ValueError("Florence-2 requires matching I/O and weight precision; use -p fp32 for WebGPU FP32.")
        unsupported_options = (
            "use_paged_attention",
            "enable_cuda_graph",
            "enable_webgpu_graph",
            "exclude_embeds",
            "exclude_lm_head",
            "prune_lm_head",
            "include_hidden_states",
            "aux_hidden_state_layers",
        )
        unsupported = [key for key in unsupported_options if extra_options.get(key)]
        unsupported.extend(
            key for key in ("num_hidden_layers", "embedding_quant_type") if extra_options.get(key) is not None
        )
        if unsupported:
            raise ValueError(f"Florence-2 does not support these export options: {', '.join(unsupported)}.")
        if list(config.vision_config.image_feature_source) != ["spatial_avg_pool", "temporal_avg_pool"]:
            raise ValueError("Florence-2 export requires spatial_avg_pool followed by temporal_avg_pool.")
        text = config.text_config
        if text.encoder_layers != text.decoder_layers or text.encoder_attention_heads != text.decoder_attention_heads:
            raise ValueError("Florence-2 export requires matching encoder and decoder layer and head counts.")
        if not text.tie_word_embeddings:
            raise ValueError("Florence-2 export requires a tied language model head.")
        super().__init__(config, io_dtype, onnx_dtype, ep, cache_dir, extra_options)
        if (
            self.text.decoder_start_token_id != self.text.eos_token_id
            or getattr(self.text, "forced_bos_token_id", self.text.bos_token_id) != self.text.bos_token_id
            or getattr(self.text, "forced_eos_token_id", self.text.eos_token_id) != self.text.eos_token_id
            or self.text.scale_embedding
            or self.text.activation_function != "gelu"
        ):
            raise ValueError("Florence-2 requires the original checkpoint's token and BART configuration.")
        self.image_config = load_florence2_image_config(
            self.model_name_or_path, cache_dir=cache_dir, token=self.hf_token, revision=self.revision
        )
        image = self.image_config
        if (
            image.get("size") != {"height": 768, "width": 768}
            or image.get("resample") != 3
            or image.get("do_center_crop", True)
            or not all(image.get(flag, True) for flag in ("do_resize", "do_rescale", "do_normalize"))
        ):
            raise ValueError("Florence-2 requires fixed 768 x 768 bicubic preprocessing.")
        self.encoder = Florence2Encoder(config, io_dtype, onnx_dtype, ep, cache_dir, extra_options, 768)
        for names, supported in (
            (self.input_names, {"input_ids", "past_key_values.key", "past_key_values.value"}),
            (self.output_names, {"logits", "present.key", "present.value"}),
        ):
            for name in names.keys() - supported:
                del names[name]

    def make_model(self, input_path):
        weights = load_florence2_weights(
            input_path or self.model_name_or_path,
            self.text,
            self.encoder.vision,
            cache_dir=self.cache_dir,
            token=self.hf_token,
            revision=self.revision,
        )
        self.encoder.build(weights)
        self.tensor_input("input_ids", ir.DataType.INT32, [1, "step_length"])
        self.tensor_input("encoder_attention_mask", ir.DataType.INT32, [1, "source_length"])
        past = self.make_op_name("Shape", "decoder/PastShape", "past_key_values.0.key", start=2, end=3)
        past = self.make_op_name("Squeeze", "decoder/PastLength", past, self.constant([0]))
        positions = self.positions("decoder/Positions", "input_ids", 1, past)
        visible = self.positions("decoder/CausalKeys", "input_ids", 1, past)
        visible = self.make_op_name(
            "Concat",
            "decoder/AllKeys",
            self.make_op_name("Range", "decoder/PastKeys", self.constant(0), past, self.constant(1)),
            visible,
            axis=0,
        )
        positions_column = self.make_op_name("Unsqueeze", "decoder/Queries", positions, self.constant([1]))
        causal = self.make_op_name("Greater", "decoder/CausalMask", visible, positions_column)
        cross_mask = self.source_mask("decoder/SourceMask", "encoder_attention_mask")
        tokens = self.token_embeddings("decoder/EmbedTokens", weights.token_embeddings, "input_ids")
        hidden = self.embeddings("decoder", weights.decoder, tokens, positions)
        for i, layer in enumerate(weights.decoder.layers):
            hidden = self.decoder_layer(i, layer, hidden, causal, cross_mask)
        shared = self.weight("TokenEmbeddingWeight", weights.token_embeddings.weight)
        lm_head = self.transpose("decoder/LMHeadWeight", shared, [1, 0])
        logits = self.make_op_name("MatMul", "decoder/LMHead", hidden, lm_head)
        logits = self.make_op_name(
            "Add", "decoder/LogitsBias", logits, self.weight("decoder/LogitsBiasWeight", weights.logits_bias)
        )
        self.tensor_output("logits", logits, self.io_dtype, [1, "step_length", self.vocab_size])

    def decoder_layer(self, i, weights, hidden, causal, cross_mask):
        name = f"decoder/layer_{i}"
        self_kv, cross_kv = [], []
        for kind, projection in (("key", weights.self_attn.k_proj), ("value", weights.self_attn.v_proj)):
            past, present, cross = (
                f"past_key_values.{i}.{kind}",
                f"present.{i}.{kind}",
                f"cross_past_key_values.{i}.{kind}",
            )
            self.tensor_input(past, self.io_dtype, [1, self.num_attn_heads, "past_length", self.head_size])
            self.tensor_input(cross, self.io_dtype, [1, self.num_attn_heads, "source_length", self.head_size])
            projected = self.project_heads(f"{name}/{kind}", projection, hidden, self.num_attn_heads)
            value = self.make_op_name("Concat", f"{name}/Present{kind}", past, projected, axis=2)
            self.tensor_output(present, value, self.io_dtype, [1, self.num_attn_heads, "total_length", self.head_size])
            self_kv.append(present)
            cross_kv.append(cross)
        value = self.attention(f"{name}/Self", weights.self_attn, hidden, *self_kv, self.num_attn_heads, causal)
        hidden = self.residual_norm(f"{name}/Self", weights.self_attn_norm, hidden, value)
        value = self.attention(f"{name}/Cross", weights.cross_attn, hidden, *cross_kv, self.num_attn_heads, cross_mask)
        hidden = self.residual_norm(f"{name}/Cross", weights.cross_attn_norm, hidden, value)
        return self.finish_layer(name, weights, hidden)

    def validate_output_paths(self, out_dir):
        decoder_file = Path(self.filename)
        if (
            decoder_file.name != self.filename
            or PureWindowsPath(self.filename).name != self.filename
            or any(ord(char) < 32 or char in '<>:"/\\|?*' for char in self.filename)
            or PureWindowsPath(self.filename).is_reserved()
            or decoder_file.suffix.lower() != ".onnx"
        ):
            raise ValueError("The Florence-2 decoder filename must be a .onnx basename.")
        artifacts = [
            str(Path(out_dir, name + suffix).resolve()).casefold()
            for name in (self.encoder.filename, self.filename)
            for suffix in ("", ".data", ".saving", ".data.saving")
        ]
        if len(set(artifacts)) != len(artifacts):
            raise ValueError("Florence-2 encoder and decoder output paths must not overlap.")

    def save_model(self, out_dir):
        self.validate_output_paths(out_dir)
        self.encoder.save_model(out_dir)
        super().save_model(out_dir)

    def load_generation_config(self, extra_kwargs):
        return GenerationConfig()

    def resolve_special_token_ids(self, config, extra_kwargs):
        return self.text.bos_token_id, self.text.eos_token_id, self.text.pad_token_id

    def make_genai_config(self, config, extra_kwargs, out_dir):
        self.validate_output_paths(out_dir)
        super().make_genai_config(self.text, extra_kwargs, out_dir)

    def update_genai_config(self, genai_config):
        model = genai_config["model"]
        model["decoder_start_token_id"] = self.text.decoder_start_token_id
        model["encoder"] = {
            "filename": self.encoder.filename,
            "outputs": {
                "cross_present_key_names": "cross_present.%d.key",
                "cross_present_value_names": "cross_present.%d.value",
            },
        }
        model["vision"] = {"config_filename": "vision_processing.json", "num_visual_tokens": self.encoder.visual_tokens}
        model["decoder"]["inputs"].update(
            cross_past_key_names="cross_past_key_values.%d.key", cross_past_value_names="cross_past_key_values.%d.value"
        )
        genai_config["search"].update(do_sample=False, no_repeat_ngram_size=0, num_beams=1, num_return_sequences=1)

    def save_processing(self, model_name_or_path, extra_kwargs, out_dir):
        tokenizer = self.load_tokenizer(model_name_or_path, self.extra_options, token=self.hf_token, **extra_kwargs)
        if len(tokenizer) != self.vocab_size:
            raise ValueError("Florence-2 tokenizer vocabulary does not match the decoder.")
        tokenizer.model_max_length = self.context_length - self.encoder.visual_tokens
        tokenizer.save_pretrained(out_dir)
        # Extensions loads the serialized BPE through its generic fast tokenizer dispatch.
        tokenizer_config = Path(out_dir, "tokenizer_config.json")
        metadata = json.loads(tokenizer_config.read_text(encoding="utf-8"))
        metadata["tokenizer_class"] = "PreTrainedTokenizerFast"
        tokenizer_config.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        image = self.image_config
        operations = [
            ("DecodeImage", {"color_space": "RGB"}),
            ("Resize", {**image["size"], "interpolation": "CUBIC"}),
            ("Rescale", {"rescale_factor": image.get("rescale_factor", 1 / 255)}),
            ("Normalize", {"mean": image["image_mean"], "std": image["image_std"]}),
            ("Permute3D", {"dims": [2, 0, 1]}),
        ]
        processor = {
            "name": "florence2_image_processor",
            "transforms": [
                {"operation": {"name": kind.lower(), "type": kind, "attrs": attrs}} for kind, attrs in operations
            ],
        }
        Path(out_dir, "vision_processing.json").write_text(
            json.dumps({"processor": processor}, indent=2), encoding="utf-8"
        )

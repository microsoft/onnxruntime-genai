#!/usr/bin/env python3
# Copyright (C) [2026] Advanced Micro Devices, Inc. All rights reserved.
# Portions of this file consist of AI generated content.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License. See License.txt in the project root for
# license information.

"""
Generate a tiny "nemotron_h_omni" model for testing the vision / speech -> embedding -> decoder pipeline.

Every encoder is a fixed linear map, so a test can compute the rows it must return from the
pixels it passes in and tell which slice each row came from.

  vision.onnx        pixel_values [1, 3, H, W] -> image_features [rows, 4]
                     Each 32x32 block of the image (a 16-pixel patch, pixel-shuffled by 2, as in the
                     published export) is averaged to one row (r, g, b, r + g + b), in row-major
                     block order. Traced for batch 1, as the published export is.
  speech.onnx        audio_embeds [1, T, 2], audio_attention_mask [1, T] -> audio_features [T, 4]
                     Each masked frame (a, b) becomes the row (a, b, a + b, a - b).
  embedding.onnx     input_ids [B, L], image_features [N, 4], audio_features [M, 4] -> inputs_embeds [B, L, 4]
                     Token lookup, with the image rows written, in order, at the <image> positions
                     and the audio rows at the <so_embedding> positions.
  decoder.onnx       inputs_embeds, attention_mask, past_key_values.0.{key,value} -> logits, present.0.*
                     The decoder of create_dummy_llava_models.py: the logits depend on every
                     embedding so far and on its position.

Graphs a test selects with a config overlay. video.onnx takes the place of vision.onnx the way
video_overlay.json of the published export does; each of the others breaks one assumption of
the default graphs:

  video.onnx                  pixel_values_videos [frames, 3, H, W] -> image_features [rows, 4]
                              The RGB frames of a clip, in one run, as the published video
                              export takes them. Consecutive frames are paired into tubelets in
                              the graph, so the rows of a pair are (r1 + 2 r2, g1 + 2 g2,
                              b1 + 2 b2, sum of the six): swapped frames show, and so do frames
                              run one at a time on the image encoder.
  vision_rank3.onnx           the image encoder returning [1, rows, 4]
  vision_batched.onnx         pixel_values [N, 3, H, W] in one run, returning [rows, 4]
  vision_batched_rank3.onnx   the same, returning [N, rows of one slice, 4]
  vision_tiles.onnx           pixel_values [1, 3, 64, 64]: an encoder exported for fixed-size tiles
  vision_fp16.onnx            the image encoder taking float16 pixels, as the published export does
  video_scaled.onnx           the video encoder with a second input, feature_scale [1]
  speech_with_image_features.onnx
                              the speech encoder with an extra input named image_features
  embedding_without_image_features.onnx
                              an embedding graph that takes no image_features

The tokenizer knows the ten digits and the special tokens <unk>, <s>, </s>, <image>, <img>, </img>
and <so_embedding>.

Images for the native processor, one for each way it can treat the size of an image that
test/images/sheet.png, which it enlarges, does not cover. They are lossless, so every decoder
reads the same pixels:

  image_640x416.png           a size that is a patch grid already: not resized
  image_3328x1920.png         more patches than an image may have: reduced to 2400x1408

Usage:
    python create_dummy_nemotron_omni_models.py --output test/models/nemotron-omni
"""

import argparse
import json
import os
import struct
import zlib

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HIDDEN_SIZE = 4
POOL = 32  # pixels per feature row along each side
AUDIO_WIDTH = 2
SPECIAL_TOKENS = ["<unk>", "<s>", "</s>", "<image>", "<img>", "</img>", "<so_embedding>"]
IMAGE_TOKEN_ID = SPECIAL_TOKENS.index("<image>")
AUDIO_TOKEN_ID = SPECIAL_TOKENS.index("<so_embedding>")
VOCAB = SPECIAL_TOKENS + [str(d) for d in range(10)]
VOCAB_SIZE = len(VOCAB)
CONTEXT_LENGTH = 1024
OPSET = 17
IR_VERSION = 8

IMAGE_WEIGHT = np.array([[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1]], dtype=np.float32)
VIDEO_WEIGHT = np.array(
    [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1], [2, 0, 0, 1], [0, 2, 0, 1], [0, 0, 2, 1]], dtype=np.float32
)
AUDIO_WEIGHT = np.array([[1, 0, 1, 1], [0, 1, 1, -1]], dtype=np.float32)


def _save(graph, path):
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])
    model.ir_version = IR_VERSION
    onnx.checker.check_model(model)
    onnx.save(model, path)


def _int64(name, values):
    return numpy_helper.from_array(np.array(values, dtype=np.int64), name)


def make_vision(
    path, *, video=False, batch=1, height="height", width="width", rank3=False, scaled=False, fp16=False
):
    """Average each POOL x POOL block of a [batch, 3, H, W] tensor and project it to one row.

    With `video`, the batch is the frames of a clip and each row is made from a pair of them.
    """
    pixels = "pixel_values_videos" if video else "pixel_values"
    weight = VIDEO_WEIGHT if video else IMAGE_WEIGHT
    width_in = weight.shape[0]
    rows_shape = [0, -1, width_in] if rank3 else [-1, width_in]
    nodes = [
        helper.make_node(
            "AveragePool",
            ["pixels_float" if fp16 else pixels],
            ["pooled"],
            kernel_shape=[POOL, POOL],
            strides=[POOL, POOL],
        )
    ]
    if fp16:
        nodes.insert(0, helper.make_node("Cast", [pixels], ["pixels_float"], to=TensorProto.FLOAT))
    initializers = [numpy_helper.from_array(weight, "weight"), _int64("rows_shape", rows_shape)]
    if video:
        # [2 * tubelets, 3, h, w] -> [tubelets, 6, h, w]: frames 2t and 2t + 1 side by side in the channels.
        nodes.append(helper.make_node("Reshape", ["pooled", "pairs_shape"], ["paired"]))
        initializers.append(_int64("pairs_shape", [-1, 2 * 3, 0, 0]))
    nodes += [
        helper.make_node("Transpose", ["paired" if video else "pooled"], ["blocks"], perm=[0, 2, 3, 1]),
        helper.make_node("Reshape", ["blocks", "rows_shape"], ["rows"]),
        helper.make_node("MatMul", ["rows", "weight"], ["projected" if scaled else "image_features"]),
    ]
    pixels_type = TensorProto.FLOAT16 if fp16 else TensorProto.FLOAT
    inputs = [helper.make_tensor_value_info(pixels, pixels_type, [batch, 3, height, width])]
    if scaled:
        nodes.append(helper.make_node("Mul", ["projected", "feature_scale"], ["image_features"]))
        inputs.append(helper.make_tensor_value_info("feature_scale", TensorProto.FLOAT, [1]))
    output_shape = [batch, "rows", HIDDEN_SIZE] if rank3 else ["rows", HIDDEN_SIZE]
    graph = helper.make_graph(
        nodes,
        "vision",
        inputs,
        [helper.make_tensor_value_info("image_features", TensorProto.FLOAT, output_shape)],
        initializers,
    )
    _save(graph, path)


def make_speech(path, *, with_image_features=False):
    nodes = [
        helper.make_node("Cast", ["audio_attention_mask"], ["mask"], to=TensorProto.FLOAT),
        helper.make_node("Unsqueeze", ["mask", "last_axis"], ["mask_3d"]),
        helper.make_node("Mul", ["audio_embeds", "mask_3d"], ["masked"]),
        helper.make_node("Reshape", ["masked", "rows_shape"], ["rows"]),
        helper.make_node("MatMul", ["rows", "weight"], ["projected" if with_image_features else "audio_features"]),
    ]
    inputs = [
        helper.make_tensor_value_info("audio_embeds", TensorProto.FLOAT, [1, "frames", AUDIO_WIDTH]),
        helper.make_tensor_value_info("audio_attention_mask", TensorProto.INT64, [1, "frames"]),
    ]
    if with_image_features:
        # A second graph that calls one of its inputs image_features, as the embedding graph does.
        nodes += [
            helper.make_node("ReduceSum", ["image_features", "first_axis"], ["image_sum"], keepdims=0),
            helper.make_node("Add", ["projected", "image_sum"], ["audio_features"]),
        ]
        inputs.append(helper.make_tensor_value_info("image_features", TensorProto.FLOAT, ["num_rows", HIDDEN_SIZE]))
    graph = helper.make_graph(
        nodes,
        "speech",
        inputs,
        [helper.make_tensor_value_info("audio_features", TensorProto.FLOAT, ["frames", HIDDEN_SIZE])],
        [
            numpy_helper.from_array(AUDIO_WEIGHT, "weight"),
            _int64("rows_shape", [-1, AUDIO_WIDTH]),
            _int64("last_axis", [-1]),
        ]
        + ([_int64("first_axis", [0])] if with_image_features else []),
    )
    _save(graph, path)


def _scatter(prefix, token_id_name, features_name, embeds_in, embeds_out):
    """Write the rows of `features_name`, in order, at the positions of input_ids holding one token."""
    p = prefix
    return [
        helper.make_node("Equal", ["input_ids", token_id_name], [f"{p}_is"]),
        helper.make_node("Reshape", [f"{p}_is", "flat"], [f"{p}_is_flat"]),
        helper.make_node("Cast", [f"{p}_is_flat"], [f"{p}_is_int"], to=TensorProto.INT64),
        helper.make_node("CumSum", [f"{p}_is_int", "zero"], [f"{p}_rank"]),
        helper.make_node("Sub", [f"{p}_rank", "one"], [f"{p}_index"]),
        # A zero row after the features keeps the Gather in range when there are none (text-only
        # prompts and decode steps); positions that do not hold the token point at it.
        helper.make_node("Concat", [features_name, "zero_row"], [f"{p}_padded"], axis=0),
        helper.make_node("Shape", [features_name], [f"{p}_shape"]),
        helper.make_node("Gather", [f"{p}_shape", "zero"], [f"{p}_count"], axis=0),
        helper.make_node("Where", [f"{p}_is_flat", f"{p}_index", f"{p}_count"], [f"{p}_safe_index"]),
        helper.make_node("Gather", [f"{p}_padded", f"{p}_safe_index"], [f"{p}_picked"], axis=0),
        helper.make_node("Reshape", [f"{p}_picked", "embeds_shape"], [f"{p}_embeds"]),
        helper.make_node("Unsqueeze", [f"{p}_is", "last_axis"], [f"{p}_is_3d"]),
        helper.make_node("Where", [f"{p}_is_3d", f"{p}_embeds", embeds_in], [embeds_out]),
    ]


def make_embedding(path, rng, *, with_image_features=True):
    table = rng.standard_normal((VOCAB_SIZE, HIDDEN_SIZE)).astype(np.float32)
    nodes = [
        helper.make_node("Gather", ["embedding_table", "input_ids"], ["text_embeds"]),
        helper.make_node("Shape", ["text_embeds"], ["embeds_shape"]),
    ]
    inputs = [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch_size", "sequence_length"])]
    embeds = "text_embeds"
    if with_image_features:
        nodes += _scatter("image", "image_token_id", "image_features", embeds, "with_images")
        inputs.append(
            helper.make_tensor_value_info("image_features", TensorProto.FLOAT, ["num_image_tokens", HIDDEN_SIZE])
        )
        embeds = "with_images"
    nodes += _scatter("audio", "audio_token_id", "audio_features", embeds, "inputs_embeds")
    inputs.append(helper.make_tensor_value_info("audio_features", TensorProto.FLOAT, ["num_audio_tokens", HIDDEN_SIZE]))
    initializers = [
        numpy_helper.from_array(table, "embedding_table"),
        numpy_helper.from_array(np.array(AUDIO_TOKEN_ID, dtype=np.int64), "audio_token_id"),
        numpy_helper.from_array(np.array(0, dtype=np.int64), "zero"),
        numpy_helper.from_array(np.array(1, dtype=np.int64), "one"),
        _int64("flat", [-1]),
        _int64("last_axis", [-1]),
        numpy_helper.from_array(np.zeros((1, HIDDEN_SIZE), dtype=np.float32), "zero_row"),
    ]
    if with_image_features:
        initializers.append(numpy_helper.from_array(np.array(IMAGE_TOKEN_ID, dtype=np.int64), "image_token_id"))
    graph = helper.make_graph(
        nodes,
        "embedding",
        inputs,
        [
            helper.make_tensor_value_info(
                "inputs_embeds", TensorProto.FLOAT, ["batch_size", "sequence_length", HIDDEN_SIZE]
            )
        ],
        initializers,
    )
    _save(graph, path)


def make_decoder(path, rng):
    weight = rng.standard_normal((HIDDEN_SIZE, VOCAB_SIZE)).astype(np.float32)
    kv_shape = ["batch_size", 1, "past_sequence_length", HIDDEN_SIZE]
    present_shape = ["batch_size", 1, "total_sequence_length", HIDDEN_SIZE]
    nodes = [
        # positions = past_sequence_length + [1, ..., sequence_length], shaped [1, L, 1]
        helper.make_node("Shape", ["past_key_values.0.key"], ["past_shape"]),
        helper.make_node("Gather", ["past_shape", "two"], ["past_length"], axis=0),
        helper.make_node("Shape", ["inputs_embeds"], ["embeds_shape"]),
        helper.make_node("Gather", ["embeds_shape", "one"], ["sequence_length"], axis=0),
        helper.make_node("Add", ["past_length", "one"], ["first_position"]),
        helper.make_node("Add", ["first_position", "sequence_length"], ["end_position"]),
        helper.make_node("Range", ["first_position", "end_position", "one"], ["positions"]),
        helper.make_node("Cast", ["positions"], ["positions_float"], to=TensorProto.FLOAT),
        helper.make_node("Unsqueeze", ["positions_float", "position_axes"], ["position_weights"]),
        helper.make_node("Mul", ["inputs_embeds", "position_weights"], ["weighted_embeds"]),
        helper.make_node("Unsqueeze", ["weighted_embeds", "head_axis"], ["embeds_4d"]),
        helper.make_node("Concat", ["past_key_values.0.key", "embeds_4d"], ["present.0.key"], axis=2),
        helper.make_node("Concat", ["past_key_values.0.value", "embeds_4d"], ["present.0.value"], axis=2),
        helper.make_node("ReduceSum", ["past_key_values.0.key", "sequence_axis"], ["past_sum"], keepdims=0),
        helper.make_node("CumSum", ["weighted_embeds", "one"], ["running_sum"]),
        helper.make_node("Add", ["running_sum", "past_sum"], ["state"]),
        helper.make_node("Sin", ["state"], ["hidden"]),
        helper.make_node("MatMul", ["hidden", "lm_head"], ["digit_logits"]),
        helper.make_node("Add", ["digit_logits", "lm_bias"], ["logits"]),
    ]
    # Only digits are ever generated, so a run always lasts until max_length.
    bias = np.zeros(VOCAB_SIZE, dtype=np.float32)
    bias[: len(SPECIAL_TOKENS)] = -1e4
    initializers = [
        numpy_helper.from_array(weight, "lm_head"),
        numpy_helper.from_array(bias, "lm_bias"),
        _int64("head_axis", [1]),
        _int64("sequence_axis", [2]),
        _int64("position_axes", [0, 2]),
        numpy_helper.from_array(np.array(1, dtype=np.int64), "one"),
        numpy_helper.from_array(np.array(2, dtype=np.int64), "two"),
    ]
    graph = helper.make_graph(
        nodes,
        "decoder",
        [
            helper.make_tensor_value_info(
                "inputs_embeds", TensorProto.FLOAT, ["batch_size", "sequence_length", HIDDEN_SIZE]
            ),
            helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["batch_size", "total_sequence_length"]),
            helper.make_tensor_value_info("past_key_values.0.key", TensorProto.FLOAT, kv_shape),
            helper.make_tensor_value_info("past_key_values.0.value", TensorProto.FLOAT, kv_shape),
        ],
        [
            helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch_size", "sequence_length", VOCAB_SIZE]),
            helper.make_tensor_value_info("present.0.key", TensorProto.FLOAT, present_shape),
            helper.make_tensor_value_info("present.0.value", TensorProto.FLOAT, present_shape),
        ],
        initializers,
    )
    _save(graph, path)


IMAGE_PALETTE = np.array(
    [
        [255, 255, 255],
        [0, 0, 0],
        [214, 39, 40],
        [44, 160, 44],
        [31, 119, 180],
        [255, 187, 120],
        [148, 103, 189],
        [23, 190, 207],
        [127, 127, 127],
        [140, 86, 75],
        [227, 119, 194],
        [188, 189, 34],
    ],
    dtype=np.uint8,
)


def make_image(path, width, height):
    """An 8-bit palette PNG of what a resize changes: flat areas with hard edges, stripes finer
    than a patch, and a disc of diagonal bands. Written here, so it needs no imaging library."""
    y, x = np.mgrid[0:height, 0:width]
    indices = (x // 96 + 2 * (y // 64)) % 7
    stripe_width = 1 + (x // 416) % 4
    indices = np.where((y // 160) % 3 == 1, 7 + (x // stripe_width) % 2, indices)
    disc = (x - width // 2) ** 2 + (y - height // 2) ** 2 < (height // 3) ** 2
    indices = np.where(disc, 9 + ((x + y) // 24) % 3, indices).astype(np.uint8)

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    # Each row starts with its filter type; 0 stores the row as it is.
    rows = np.concatenate([np.zeros((height, 1), dtype=np.uint8), indices], axis=1)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 3, 0, 0, 0)))
        f.write(chunk(b"PLTE", IMAGE_PALETTE.tobytes()))
        f.write(chunk(b"IDAT", zlib.compress(rows.tobytes(), 9)))
        f.write(chunk(b"IEND", b""))


def make_tokenizer(output):
    added = [
        {
            "id": i,
            "content": t,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for i, t in enumerate(SPECIAL_TOKENS)
    ]
    tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": None,
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<unk>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": {t: i for i, t in enumerate(VOCAB)},
            "merges": [],
        },
    }
    tokenizer_config = {
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
        "model_max_length": CONTEXT_LENGTH,
        "tokenizer_class": "PreTrainedTokenizerFast",
    }
    with open(os.path.join(output, "tokenizer.json"), "w") as f:
        json.dump(tokenizer, f, indent=2)
        f.write("\n")
    with open(os.path.join(output, "tokenizer_config.json"), "w") as f:
        json.dump(tokenizer_config, f, indent=2)
        f.write("\n")


def make_config(output):
    genai_config = {
        "model": {
            "type": "nemotron_h_omni",
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
            "vocab_size": VOCAB_SIZE,
            "context_length": CONTEXT_LENGTH,
            "decoder": {
                "filename": "decoder.onnx",
                "hidden_size": HIDDEN_SIZE,
                "head_size": HIDDEN_SIZE,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "num_hidden_layers": 1,
                "inputs": {
                    "inputs_embeds": "inputs_embeds",
                    "attention_mask": "attention_mask",
                    "past_key_names": "past_key_values.%d.key",
                    "past_value_names": "past_key_values.%d.value",
                },
                "outputs": {
                    "logits": "logits",
                    "present_key_names": "present.%d.key",
                    "present_value_names": "present.%d.value",
                },
                "session_options": {"provider_options": []},
            },
            "embedding": {
                "filename": "embedding.onnx",
                "inputs": {
                    "input_ids": "input_ids",
                    "image_features": "image_features",
                    "audio_features": "audio_features",
                },
                "outputs": {"inputs_embeds": "inputs_embeds"},
            },
            "vision": {
                "filename": "vision.onnx",
                "inputs": {"pixel_values": "pixel_values"},
                "outputs": {"image_features": "image_features"},
            },
            "speech": {
                "filename": "speech.onnx",
                "inputs": {"audio_embeds": "audio_embeds", "attention_mask": "audio_attention_mask"},
                "outputs": {"audio_features": "audio_features"},
            },
        },
        "search": {
            "do_sample": False,
            "max_length": CONTEXT_LENGTH,
            "num_beams": 1,
            "past_present_share_buffer": False,
            "top_k": 1,
        },
    }
    with open(os.path.join(output, "genai_config.json"), "w") as f:
        json.dump(genai_config, f, indent=4)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    def path(name):
        return os.path.join(args.output, name)

    rng = np.random.default_rng(0)
    make_vision(path("vision.onnx"))
    make_vision(path("video.onnx"), video=True, batch="frames")
    make_vision(path("vision_rank3.onnx"), rank3=True)
    make_vision(path("vision_batched.onnx"), batch="slices")
    make_vision(path("vision_batched_rank3.onnx"), batch="slices", rank3=True)
    make_vision(path("vision_tiles.onnx"), height=2 * POOL, width=2 * POOL)
    make_vision(path("vision_fp16.onnx"), fp16=True)
    make_vision(path("video_scaled.onnx"), video=True, batch="frames", scaled=True)
    make_speech(path("speech.onnx"))
    make_speech(path("speech_with_image_features.onnx"), with_image_features=True)
    make_embedding(path("embedding.onnx"), rng)
    make_embedding(path("embedding_without_image_features.onnx"), np.random.default_rng(0), with_image_features=False)
    make_decoder(path("decoder.onnx"), rng)
    make_image(path("image_640x416.png"), 640, 416)
    make_image(path("image_3328x1920.png"), 3328, 1920)
    make_tokenizer(args.output)
    make_config(args.output)


if __name__ == "__main__":
    main()

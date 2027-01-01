#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Unified Qwen3.8-Flash-Next RC5 (`qwen4_graph`) package builder with KL-similarity `(x INT4 + y INT3 + z INT2)`
QMoE layer partitioning, predefined RC5 configurations, context-tier graphs, and unified GPU + QMoE offload support.

Key capabilities:
1. Predefined RC5 configurations (`--preset` / `--presets`) reproducing our shipping and candidate RC5 packages:
   - `qwen_flash_next_int4_int8_rc5_contrib_dflash2` (`all_int4`: `x=48, y=0, z=0`, `4.000` avg bits)
   - `qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_top16_44_33_b64` (`top16_44_33_b64`: `x=16, y=32, z=0`, `3.333` avg bits)
   - `qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_top08_44_33_b64` (`top08_44_33_b64`: `x=8, y=40, z=0`, `3.167` avg bits)
   - `qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b375_x02_y14_z32_dp23_b64` (`2b375_x02_y14_z32_dp23_b64`: `x=2, y=14, z=32`, `2.375` avg bits)
   - Additional sub-3-bit champions (`3b0_x06_y36_z06_dp3_b64`, `2b8_x04_y30_z14_dp3_b64`, `2b5_x02_y20_z26_dp3_b64`,
     `2b375_x00_y18_z30_dp23_b64`, `2b25_x00_y12_z36_dp2_b64`, `2b125_x00_y06_z42_dp2_b64`, `2b0_x00_y00_z48_b64`).
2. Arbitrary `(x INT4 + y INT3 + z INT2)` QMoE layer counts (`-x / --x-int4`, `-y / --y-int3`, `-z / --z-int2` or `--qmoe-xyz X,Y,Z`)
   using 48-layer KL similarity / divergence profiles (`--kl-mode {auto,rank,dp23,dp3,dp2,dp4}` or `--kl-study-json`) to sort and
   partition QMoE layers.
3. Single-package support for BOTH pure GPU execution and QMoE CPU/GPU hybrid offload:
   - Standard `com.microsoft::QMoE` nodes with `router_weights` (input 14) cleared (`swiglu_fusion=1`, `normalize_routing_weights=1`).
   - Built-in `runtime_profiles` in `genai_config.json` (`consumer-gpu-16g`, `consumer-gpu-16g-host-48g`,
     `consumer-gpu-24g`, `consumer-gpu-24g-host-64g`,
     `consumer-gpu-30g-ram-48g-32k`, `consumer-gpu-30g-ram-48g-32k-full`, `consumer-gpu-32g`) plus `expert-profile.bin`
     (STRP v1 popularity profile), so datacenter GPUs (`> 36.5 GB` VRAM) run full-HBM GPU mode automatically while 20-36.5 GB
     GPUs (or `ORTGENAI_ENABLE_RUNTIME_PROFILE` / `ORT_QMOE_DEVICE_BUDGET_MB`) run QMoE hybrid offload on the exact same model folder.
   - Optional explicit offload flags (`--offload-mode`, `--offload-placement`, `--device-expert-bytes`, `--host-expert-bytes`,
     `--target-resident-slots`, `--total-resident-slots`, `--uniform-profile-slots`) to stamp `session.moe.offload.*` entries directly
     onto `decoder.session_options`.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import re
import shutil
import struct
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import wraps
from pathlib import Path, PurePosixPath

import graph_builder as gb
import numpy as np
import onnx
import torch
from dense_calibration import InputMoments, best_scales, feedback_factor, round_with_feedback
from drafter_package import check_drafter, replace_drafter
from fused_kernels import SINGLE_REQUEST_PROFILE, adapt_resident_profiles, apply_fused_kernels
from onnx import TensorProto, helper, numpy_helper
from package_config import migrate_qwen4_graph_config, normalize_qwen4_graph_section
from package_io import (
    ALIGN,
    CONTEXT_TIERS,
    QWEN4_TARGET_BLOCKS_32K,
    QWEN4_TARGET_BLOCKS_128K,
    QWEN4_TARGET_BLOCKS_256K,
    HFCheckpointReader,
    align_up,
    apply_clean_package_config,
    build_context_tier_model,
    checkpoint_fingerprint,
    compute_gguf_model_weight_stats,
    default_gguf_runtime_profiles,
    default_qmoe_runtime_profiles,
    ensure_unified_dynamic_cache_model,
    estimate_qmoe_peak_vram_and_thresholds,
    existing_popularity_file,
    finalize_clean_package_dir,
    is_clean_package_removable_file,
    load_runtime_profiles_from_json,
    make_ext_init,
    model_external_data_files,
    package_relative_name,
    qwen4_dflash2_aux_blocks,
    qwen4_num_blocks,
    resolve_inside_root as _resolve_inside_root,
    resolve_runtime_profile_graphs,
    set_runtime_profiles_popularity_file,
)
from package_paths import reject_output_overlap
from precision_options import (
    PLE_SSD_ALIGN,
    PrecisionConfig,
    add_precision_cli_args,
    apply_external_data_layout,
    apply_precision_config_to_package,
    precision_config_needs_hf_checkpoint,
    resolve_precision_config,
)
from rope import DEFAULT_ROPE, ContextCapacity, RopeConfig, position_config, validate_reused_positions, yarn_parameters
from tree_package import MAX_TREE_BUDGET, MIN_TREE_BUDGET, finish_tree_package

PLE_INT8_SCALE = 0.000703105776
DEFAULT_QWEN4_35B_RUNTIME_PROFILES_JSON = Path(__file__).resolve().parent / "runtime_profiles_qwen4_35b_a3b.json"
STRP_MAGIC = 0x50525453
EXPERT_PROFILE_NAME = "expert-profile.bin"

DEFAULT_HF_DIR = Path("/data/tlwu/Qwen3.8-Flash-Next")
DEFAULT_DFLASH_DIR = Path("/data/tlwu/Qwen3.8-Flash-Next-DFlash2")
PROTOCOL_BOUNDARY_TOKEN_IDS = {
    "bot_token_id": 248058,
    "eot_token_id": 248059,
    "bor_token_id": 248068,
    "eor_token_id": 248069,
}
DEFAULT_ENGINE_CONFIG = {
    "dynamic_batching": {
        "max_batch_size": 1,
        "max_scheduled_tokens": 8192,
    }
}
DEFAULT_MAX_CONTEXT_LENGTH = 262144

OFFLOAD_MODES = ("required", "auto")
OFFLOAD_PLACEMENTS = ("adaptive", "static")
OFFLOAD_OPTION_PREFIX = "session.moe.offload."
ROUTER_WEIGHTS_INPUT = 14
UNSUPPORTED_OFFLOAD_INPUTS = (8, 9, 10, 11, 12, 13, 14, 17, 18, 19, 20)
OFFLOAD_WEIGHT_INPUTS = (2, 3, 5, 6)
NVFP4_GLOBAL_SCALE_INPUTS = (15, 16)

REMOVED_OPTIONS = {
    "--migrate-shared-onnx": "it rewrites legacy 26-input QMoEOffload graphs, and the runtime has no QMoEOffload operator",
    "--out-onnx": "it belongs to --migrate-shared-onnx",
    "--strip-phase": "it belongs to --migrate-shared-onnx",
    "--strip-stats": "it belongs to --migrate-shared-onnx",
    "--target-spare-slots": "spare slots are the runtime's decision; choose --offload-placement static (none) or adaptive",
    "--dense-offload-qmoe": "it rewrote dense/model.onnx to the QMoEOffload operator, which the runtime does not have",
    "--dense-stream-min-rows": "it set attributes of the QMoEOffload operator, which the runtime does not have",
    "--dense-stream-wave": "it set attributes of the QMoEOffload operator, which the runtime does not have",
}

# fmt: off
# 48-layer single-layer KL sensitivity ranking (most sensitive -> least sensitive when quantized from INT4):
RANKED_SENSITIVE_LAYERS: tuple[int, ...] = (
    27, 2, 0, 29, 26, 7, 3, 1, 4, 13, 10, 5, 12, 8, 9, 6,
    24, 25, 15, 14, 28, 30, 16, 18, 11, 33, 39, 32, 19, 34, 17, 31,
    21, 35, 23, 38, 22, 36, 46, 37, 40, 20, 43, 41, 45, 42, 44, 47,
)

# Single-layer KL divergence from the 48-layer INT4 B32 reference (`dp4` costs):
KL_SINGLE_INT3_B64: tuple[float, ...] = (
    0.028866, 0.030570, 0.028318, 0.023054, 0.026862, 0.022529, 0.020582, 0.022105,
    0.019310, 0.019404, 0.021704, 0.019183, 0.021730, 0.020985, 0.019793, 0.018960,
    0.017359, 0.016832, 0.016958, 0.013846, 0.011894, 0.014480, 0.017076, 0.012894,
    0.017265, 0.017447, 0.020004, 0.018149, 0.016618, 0.019304, 0.012021, 0.013757,
    0.013711, 0.013395, 0.011802, 0.011763, 0.008537, 0.011010, 0.008003, 0.011320,
    0.009495, 0.008055, 0.006624, 0.007957, 0.005410, 0.006203, 0.007243, 0.005695,
)
KL_SINGLE_INT3_B32: tuple[float, ...] = (
    0.027516, 0.024475, 0.027448, 0.024496, 0.026893, 0.023450, 0.022847, 0.023520,
    0.021115, 0.021440, 0.020802, 0.018795, 0.017193, 0.017938, 0.019460, 0.018783,
    0.019131, 0.016324, 0.014028, 0.013046, 0.012338, 0.013672, 0.013993, 0.012015,
    0.017650, 0.016461, 0.022144, 0.016902, 0.016120, 0.017241, 0.011874, 0.011799,
    0.013701, 0.015294, 0.009938, 0.013118, 0.007840, 0.008704, 0.008480, 0.009060,
    0.008969, 0.007876, 0.005626, 0.007647, 0.005008, 0.006181, 0.005567, 0.004616,
)
KL_SINGLE_INT2_B64: tuple[float, ...] = (
    0.039752, 0.033853, 0.038601, 0.036583, 0.037931, 0.034520, 0.031094, 0.036606,
    0.029413, 0.028467, 0.026995, 0.027690, 0.032025, 0.032707, 0.023039, 0.028972,
    0.028127, 0.024258, 0.027429, 0.022017, 0.017673, 0.022908, 0.023868, 0.024692,
    0.030882, 0.030974, 0.049393, 0.035554, 0.035097, 0.039092, 0.026996, 0.029208,
    0.036323, 0.032546, 0.025411, 0.035768, 0.021500, 0.022826, 0.027229, 0.031573,
    0.026394, 0.018789, 0.015224, 0.019687, 0.015085, 0.019096, 0.020224, 0.016387,
)
KL_SINGLE_INT2_B32: tuple[float, ...] = (
    0.040398, 0.035937, 0.037597, 0.035473, 0.039172, 0.034419, 0.033251, 0.033174,
    0.033350, 0.025448, 0.030627, 0.029146, 0.033270, 0.034246, 0.025803, 0.029305,
    0.025752, 0.023418, 0.025483, 0.021536, 0.016844, 0.020613, 0.020959, 0.019756,
    0.029752, 0.026798, 0.047265, 0.041332, 0.031265, 0.040648, 0.026096, 0.025828,
    0.033288, 0.032242, 0.026598, 0.024712, 0.019854, 0.019966, 0.021842, 0.031362,
    0.023854, 0.016365, 0.014876, 0.021694, 0.013051, 0.016450, 0.017165, 0.013978,
)

# Leave-one-out marginal KL divergence around the 48-layer INT3 B64 operating point (`dp3` costs):
KL_MARGINAL_3_TO_4_B32: tuple[float, ...] = (
    0.000300, 0.004624, -0.008380, 0.002116, 0.000186, 0.007002, 0.002262, -0.001474,
    0.002075, -0.003592, 0.001541, 0.009280, 0.003710, -0.000268, -0.001032, 0.004456,
    0.001615, 0.007907, 0.001097, 0.003729, -0.001537, 0.000029, -0.001627, 0.000035,
    -0.004738, -0.001599, -0.008474, -0.000410, -0.006690, -0.001602, 0.000936, -0.001186,
    -0.008341, 0.005931, -0.002989, -0.000156, 0.001497, -0.003304, -0.001906, -0.001786,
    -0.006153, -0.003547, 0.003667, -0.002245, -0.000832, -0.002344, -0.005103, -0.003521,
)
KL_MARGINAL_3_TO_2_B64: tuple[float, ...] = (
    0.009146, 0.017674, -0.002724, 0.003918, 0.005188, 0.010480, 0.009935, 0.004969,
    0.009991, 0.003478, 0.001439, 0.010214, 0.004181, 0.004464, 0.004890, 0.008212,
    0.000349, 0.010999, 0.007341, 0.005896, 0.008713, 0.006066, 0.007797, -0.003160,
    0.005535, 0.006267, 0.009829, 0.006775, 0.000286, 0.005219, -0.003642, 0.014451,
    0.007196, 0.008306, -0.006550, 0.003950, 0.002819, 0.001326, 0.009345, 0.016399,
    0.005220, 0.001449, 0.004430, 0.012631, 0.004531, 0.004288, 0.003628, 0.008012,
)
KL_MARGINAL_3_TO_2_B32: tuple[float, ...] = (
    0.010971, 0.019289, -0.003361, 0.004921, 0.006431, 0.007745, 0.009927, 0.008646,
    0.009898, 0.003422, 0.004595, 0.003697, 0.009629, 0.001783, -0.000220, 0.008056,
    -0.000882, 0.009417, 0.007587, 0.000238, 0.010749, 0.006242, 0.009013, 0.003900,
    0.005026, 0.004870, 0.007510, 0.024638, -0.001891, -0.008198, -0.007719, 0.008475,
    0.000528, 0.017072, -0.004817, 0.003560, -0.000195, 0.005643, 0.009662, 0.013832,
    0.002531, 0.000998, 0.004843, 0.009135, 0.004891, 0.003500, 0.007689, 0.005026,
)

# Leave-one-out marginal KL divergence around the 48-layer INT2 B64 operating point (`dp2` costs):
KL_MARGINAL_2_TO_4_B32: tuple[float, ...] = (
    0.004306, -0.013611, -0.023139, -0.015036, -0.013226, -0.005766, 0.004573, -0.000153,
    -0.007325, 0.013717, 0.002070, -0.011494, -0.007123, -0.009117, -0.013639, -0.014568,
    -0.011514, -0.010834, -0.015460, -0.009908, -0.011202, -0.008942, -0.010111, -0.003048,
    -0.002426, -0.007756, 0.007416, -0.013861, -0.010414, -0.008787, 0.004431, -0.018548,
    -0.019673, -0.016938, -0.003975, -0.005994, -0.008064, -0.000160, -0.009612, -0.014834,
    -0.012496, -0.010521, -0.009896, -0.015797, -0.006055, -0.009760, -0.018907, -0.001969,
)
KL_MARGINAL_2_TO_3_B64: tuple[float, ...] = (
    -0.007191, -0.017342, -0.024796, -0.007254, -0.009527, -0.011190, 0.009505, 0.003002,
    -0.004019, -0.001079, -0.002250, -0.011888, -0.016027, -0.007590, -0.012036, -0.004232,
    -0.000075, -0.006703, -0.016159, -0.007826, -0.005135, -0.007415, -0.006811, -0.012299,
    0.005627, 0.000136, -0.002390, -0.006925, -0.012550, -0.015572, -0.004620, -0.017152,
    -0.008360, -0.011281, -0.005421, -0.011415, -0.005411, -0.002616, -0.011037, -0.014974,
    -0.010674, -0.014591, -0.006155, -0.017069, -0.003306, -0.009796, -0.017849, 0.002595,
)

# 48-layer KL sensitivity & marginal KLD tables calibrated under RC6 (`FP32` GDN + `FP32` Indexer + `FP32` RoPE + `FP16` QKV):
RANKED_SENSITIVE_LAYERS_FP32: tuple[int, ...] = (
    2, 0, 26, 29, 1, 3, 4, 5, 18, 7, 33, 27, 28, 6, 32, 24,
    13, 31, 25, 11, 12, 16, 8, 35, 9, 15, 39, 10, 17, 38, 21, 40,
    22, 34, 30, 14, 23, 37, 19, 36, 43, 20, 45, 46, 41, 47, 44, 42,
)
KL_SINGLE_INT3_B64_FP32: tuple[float, ...] = (
    0.027692, 0.028703, 0.029138, 0.029547, 0.026133, 0.023059, 0.023210, 0.024261,
    0.021041, 0.020363, 0.021272, 0.021121, 0.023560, 0.023146, 0.020733, 0.019927,
    0.017724, 0.015676, 0.017743, 0.016256, 0.014247, 0.017840, 0.015696, 0.012967,
    0.017232, 0.015576, 0.022109, 0.017202, 0.016940, 0.018528, 0.013656, 0.012994,
    0.014050, 0.012823, 0.012386, 0.010907, 0.007680, 0.008635, 0.008073, 0.010263,
    0.009127, 0.007202, 0.005429, 0.007693, 0.005351, 0.006146, 0.006480, 0.005261,
)
KL_SINGLE_INT2_B64_FP32: tuple[float, ...] = (
    0.046458, 0.040769, 0.048297, 0.037694, 0.036964, 0.036858, 0.033493, 0.035954,
    0.030056, 0.029861, 0.029002, 0.031766, 0.031679, 0.032990, 0.023629, 0.029711,
    0.030898, 0.026841, 0.036629, 0.022619, 0.019384, 0.026241, 0.025430, 0.023262,
    0.033134, 0.032007, 0.045066, 0.035375, 0.034005, 0.041019, 0.025217, 0.032845,
    0.033189, 0.035806, 0.025384, 0.030011, 0.020658, 0.023001, 0.026547, 0.029282,
    0.026107, 0.017042, 0.014351, 0.020398, 0.016141, 0.018097, 0.017258, 0.016553,
)
KL_MARGINAL_3_TO_4_B32_FP32: tuple[float, ...] = (
    -0.001082, 0.002509, -0.008695, -0.003464, -0.002465, 0.000495, 0.001242, -0.009925,
    -0.006139, -0.003182, -0.000415, 0.001087, -0.008322, 0.002535, 0.004893, -0.000546,
    -0.002623, -0.001225, 0.002060, 0.000734, -0.003837, -0.001299, -0.004318, -0.005482,
    -0.004667, -0.003222, -0.007339, -0.003979, -0.009607, -0.002974, -0.004736, -0.006016,
    -0.017202, -0.003304, -0.008831, -0.000563, -0.000165, -0.005135, -0.004452, -0.003498,
    -0.003940, -0.002250, 0.000697, -0.000956, -0.003959, -0.001424, -0.007386, -0.002351,
)
KL_MARGINAL_3_TO_2_B64_FP32: tuple[float, ...] = (
    0.004477, 0.008201, -0.004845, -0.001998, 0.006715, 0.001596, 0.002387, 0.002264,
    -0.003408, -0.001531, 0.000476, 0.002445, -0.000426, 0.002849, 0.000864, -0.000286,
    -0.001221, -0.001059, 0.004727, 0.001312, 0.003829, 0.008355, -0.002165, -0.005352,
    0.000508, 0.002249, 0.008942, 0.004227, -0.002616, 0.003998, -0.000127, 0.012762,
    -0.000151, 0.009434, -0.014157, 0.007192, -0.003653, -0.000775, 0.009549, 0.015009,
    -0.001402, -0.000475, 0.008329, 0.015382, 0.003168, 0.008955, -0.002685, 0.011496,
)
KL_MARGINAL_2_TO_4_B32_FP32: tuple[float, ...] = (
    -0.010118, -0.005520, -0.017916, -0.013477, -0.009596, -0.012830, -0.003022, -0.004245,
    0.004246, -0.002784, -0.006533, -0.009797, -0.002877, -0.019545, -0.013639, -0.012764,
    -0.009014, -0.013910, -0.013295, -0.003081, -0.009441, -0.014177, -0.010013, -0.004412,
    0.002884, -0.006168, 0.000975, -0.008598, -0.018508, 0.005214, 0.003914, -0.025724,
    -0.018006, -0.010042, 0.001261, -0.006572, -0.008549, -0.000295, -0.009103, -0.020638,
    -0.003599, 0.003690, -0.005880, -0.007881, -0.006379, -0.009662, -0.017038, -0.001225,
)
KL_MARGINAL_2_TO_3_B64_FP32: tuple[float, ...] = (
    -0.005311, -0.017914, -0.013309, -0.008003, -0.014046, -0.010135, -0.000239, -0.007429,
    -0.001982, -0.003070, -0.005477, -0.003494, -0.010099, -0.005185, -0.012612, -0.003594,
    -0.010729, -0.010745, -0.009427, -0.000449, -0.010707, -0.021646, -0.013371, -0.004596,
    0.008825, -0.006280, -0.002779, 0.000128, -0.013641, -0.007890, -0.001974, -0.021655,
    -0.010321, -0.014047, -0.001405, -0.010786, -0.005514, -0.000363, -0.012100, -0.020676,
    -0.006096, -0.000937, -0.007267, -0.009861, -0.002339, -0.008566, -0.014504, 0.003505,
)
# fmt: on

KL_MODES = (
    "auto",
    "rank",
    "dp23",
    "dp3",
    "dp2",
    "dp4",
    "auto_fp32",
    "rank_fp32",
    "dp23_fp32",
    "dp3_fp32",
    "dp2_fp32",
    "dp4_fp32",
)

# Predefined RC5/RC6 model configurations (`--preset` / `--presets`):
RC5_CORE_PRESETS: tuple[str, ...] = (
    "qwen_flash_next_int4_int8_rc5_contrib_dflash2",
    "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_top16_44_33_b64",
    "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_top08_44_33_b64",
    "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b375_x02_y14_z32_dp23_b64",
)
RC6_CORE_PRESETS: tuple[str, ...] = (
    "qwen_flash_next_rc6_all_int4_fp32",
    "qwen_flash_next_rc6_top16_fp32",
    "qwen_flash_next_rc6_2b375_fp32",
)
RC8_CORE_PRESETS: tuple[str, ...] = (
    "qwen_flash_next_rc8_all_int4_fp32",
    "qwen_flash_next_rc8_top16_fp32",
    "qwen_flash_next_rc8_2b375_fp32",
)

PRESETS: dict[str, dict] = {
    "qwen_flash_next_int4_int8_rc5_contrib_dflash2": {
        "pkg_name": "qwen_flash_next_int4_int8_rc5_contrib_dflash2",
        "x": 48,
        "y": 0,
        "z": 0,
        "bs4": 32,
        "bs3": 64,
        "bs2": 64,
        "kl_mode": "rank",
    },
    "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_top16_44_33_b64": {
        "pkg_name": "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_top16_44_33_b64",
        "x": 16,
        "y": 32,
        "z": 0,
        "bs4": 32,
        "bs3": 64,
        "bs2": 64,
        "kl_mode": "rank",
    },
    "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_top08_44_33_b64": {
        "pkg_name": "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_top08_44_33_b64",
        "x": 8,
        "y": 40,
        "z": 0,
        "bs4": 32,
        "bs3": 64,
        "bs2": 64,
        "kl_mode": "rank",
    },
    "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b375_x02_y14_z32_dp23_b64": {
        "pkg_name": "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b375_x02_y14_z32_dp23_b64",
        "x": 2,
        "y": 14,
        "z": 32,
        "bs4": 32,
        "bs3": 64,
        "bs2": 64,
        "kl_mode": "dp23",
    },
    "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b375_x00_y18_z30_dp23_b64": {
        "pkg_name": "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b375_x00_y18_z30_dp23_b64",
        "x": 0,
        "y": 18,
        "z": 30,
        "bs4": 32,
        "bs3": 64,
        "bs2": 64,
        "kl_mode": "dp23",
    },
    "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_3b0_x06_y36_z06_dp3_b64": {
        "pkg_name": "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_3b0_x06_y36_z06_dp3_b64",
        "x": 6,
        "y": 36,
        "z": 6,
        "bs4": 32,
        "bs3": 64,
        "bs2": 64,
        "kl_mode": "dp3",
    },
    "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b8_x04_y30_z14_dp3_b64": {
        "pkg_name": "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b8_x04_y30_z14_dp3_b64",
        "x": 4,
        "y": 30,
        "z": 14,
        "bs4": 32,
        "bs3": 64,
        "bs2": 64,
        "kl_mode": "dp3",
    },
    "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b5_x02_y20_z26_dp3_b64": {
        "pkg_name": "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b5_x02_y20_z26_dp3_b64",
        "x": 2,
        "y": 20,
        "z": 26,
        "bs4": 32,
        "bs3": 64,
        "bs2": 64,
        "kl_mode": "dp3",
    },
    "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b25_x00_y12_z36_dp2_b64": {
        "pkg_name": "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b25_x00_y12_z36_dp2_b64",
        "x": 0,
        "y": 12,
        "z": 36,
        "bs4": 32,
        "bs3": 64,
        "bs2": 64,
        "kl_mode": "dp2",
    },
    "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b125_x00_y06_z42_dp2_b64": {
        "pkg_name": "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b125_x00_y06_z42_dp2_b64",
        "x": 0,
        "y": 6,
        "z": 42,
        "bs4": 32,
        "bs3": 64,
        "bs2": 64,
        "kl_mode": "dp2",
    },
    "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b0_x00_y00_z48_b64": {
        "pkg_name": "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b0_x00_y00_z48_b64",
        "x": 0,
        "y": 0,
        "z": 48,
        "bs4": 32,
        "bs3": 64,
        "bs2": 64,
        "kl_mode": "dp2",
    },
    "qwen_flash_next_rc6_all_int4_fp32": {
        "pkg_name": "qwen_flash_next_rc6_all_int4_fp32",
        "x": 48,
        "y": 0,
        "z": 0,
        "bs4": 32,
        "bs3": 64,
        "bs2": 64,
        "kl_mode": "rank",
        "precision_profile": "fp32_fp16kv_v2",
        "consolidate_data_files": True,
    },
    "qwen_flash_next_rc6_top16_fp32": {
        "pkg_name": "qwen_flash_next_rc6_top16_fp32",
        "x": 16,
        "y": 32,
        "z": 0,
        "bs4": 32,
        "bs3": 64,
        "bs2": 64,
        "kl_mode": "rank",
        "precision_profile": "fp32_fp16kv_v2",
        "consolidate_data_files": True,
    },
    "qwen_flash_next_rc6_2b375_fp32": {
        "pkg_name": "qwen_flash_next_rc6_2b375_fp32",
        "x": 2,
        "y": 14,
        "z": 32,
        "bs4": 32,
        "bs3": 64,
        "bs2": 64,
        "kl_mode": "dp23_fp32",
        "precision_profile": "fp32_fp16kv_v2",
        "consolidate_data_files": True,
    },
    "qwen_flash_next_rc8_all_int4_fp32": {
        "pkg_name": "qwen_flash_next_rc8_all_int4_fp32",
        "x": 48,
        "y": 0,
        "z": 0,
        "bs4": 32,
        "bs3": 64,
        "bs2": 64,
        "kl_mode": "rank",
        "precision_profile": "fp32_fp16kv_v2",
        "consolidate_data_files": True,
        "emit_1m_yarn_variant": True,
        "clean_package": True,
    },
    "qwen_flash_next_rc8_top16_fp32": {
        "pkg_name": "qwen_flash_next_rc8_top16_fp32",
        "x": 16,
        "y": 32,
        "z": 0,
        "bs4": 32,
        "bs3": 64,
        "bs2": 64,
        "kl_mode": "rank",
        "precision_profile": "fp32_fp16kv_v2",
        "consolidate_data_files": True,
        "emit_1m_yarn_variant": True,
        "clean_package": True,
    },
    "qwen_flash_next_rc8_2b375_fp32": {
        "pkg_name": "qwen_flash_next_rc8_2b375_fp32",
        "x": 2,
        "y": 14,
        "z": 32,
        "bs4": 32,
        "bs3": 64,
        "bs2": 64,
        "kl_mode": "dp23_fp32",
        "precision_profile": "fp32_fp16kv_v2",
        "consolidate_data_files": True,
        "emit_1m_yarn_variant": True,
        "clean_package": True,
    },
}

PRESET_ALIASES: dict[str, str] = {
    "all_int4": "qwen_flash_next_int4_int8_rc5_contrib_dflash2",
    "rc5_all_int4": "qwen_flash_next_int4_int8_rc5_contrib_dflash2",
    "top16_44_33_b64": "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_top16_44_33_b64",
    "top16": "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_top16_44_33_b64",
    "top08_44_33_b64": "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_top08_44_33_b64",
    "top08": "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_top08_44_33_b64",
    "2b375_x02_y14_z32_dp23_b64": "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b375_x02_y14_z32_dp23_b64",
    "2b375": "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b375_x02_y14_z32_dp23_b64",
    "2b375_x00_y18_z30_dp23_b64": "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b375_x00_y18_z30_dp23_b64",
    "3b0_x06_y36_z06_dp3_b64": "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_3b0_x06_y36_z06_dp3_b64",
    "2b8_x04_y30_z14_dp3_b64": "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b8_x04_y30_z14_dp3_b64",
    "2b5_x02_y20_z26_dp3_b64": "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b5_x02_y20_z26_dp3_b64",
    "2b25_x00_y12_z36_dp2_b64": "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b25_x00_y12_z36_dp2_b64",
    "2b125_x00_y06_z42_dp2_b64": "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b125_x00_y06_z42_dp2_b64",
    "2b0_x00_y00_z48_b64": "qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b0_x00_y00_z48_b64",
    "rc6_all_int4": "qwen_flash_next_rc6_all_int4_fp32",
    "rc6_all_int4_fp32": "qwen_flash_next_rc6_all_int4_fp32",
    "qwen_flash_next_rc6_all_int4": "qwen_flash_next_rc6_all_int4_fp32",
    "rc6_all_int4_fp32_fp16kv_v2": "qwen_flash_next_rc6_all_int4_fp32",
    "qwen_flash_next_rc6_all_int4_fp32_fp16kv_v2": "qwen_flash_next_rc6_all_int4_fp32",
    "rc6_top16": "qwen_flash_next_rc6_top16_fp32",
    "rc6_top16_fp32": "qwen_flash_next_rc6_top16_fp32",
    "qwen_flash_next_rc6_top16": "qwen_flash_next_rc6_top16_fp32",
    "rc6_top16_fp32_fp16kv_v2": "qwen_flash_next_rc6_top16_fp32",
    "qwen_flash_next_rc6_top16_fp32_fp16kv_v2": "qwen_flash_next_rc6_top16_fp32",
    "rc6_2b375": "qwen_flash_next_rc6_2b375_fp32",
    "rc6_2b375_fp32": "qwen_flash_next_rc6_2b375_fp32",
    "qwen_flash_next_rc6_2b375": "qwen_flash_next_rc6_2b375_fp32",
    "rc6_2b375_fp32_fp16kv_v2": "qwen_flash_next_rc6_2b375_fp32",
    "qwen_flash_next_rc6_2b375_fp32_fp16kv_v2": "qwen_flash_next_rc6_2b375_fp32",
    "rc8_all_int4": "qwen_flash_next_rc8_all_int4_fp32",
    "rc8_all_int4_fp32": "qwen_flash_next_rc8_all_int4_fp32",
    "qwen_flash_next_rc8_all_int4": "qwen_flash_next_rc8_all_int4_fp32",
    "rc8_top16": "qwen_flash_next_rc8_top16_fp32",
    "rc8_top16_fp32": "qwen_flash_next_rc8_top16_fp32",
    "qwen_flash_next_rc8_top16": "qwen_flash_next_rc8_top16_fp32",
    "rc8_2b375": "qwen_flash_next_rc8_2b375_fp32",
    "rc8_2b375_fp32": "qwen_flash_next_rc8_2b375_fp32",
    "qwen_flash_next_rc8_2b375": "qwen_flash_next_rc8_2b375_fp32",
}

# Exact block counts at block_size=256 with aux_blocks(B) = 6B + 7 (dflash2_max_snapshots=1):
#   32K  (33,024 tokens, 129 blocks/slot): B=1 -> 142 (consumer offload)
#   128K (131,072 tokens, 512 blocks/slot): B=1 -> 525 (legacy/non-clean)
#   256K (262,144 tokens, 1024 blocks/slot): B=1 -> 1037, B=2 -> 2067, B=4 -> 4127, B=8 -> 8247
DFLASH2_RESERVED_BLOCKS = qwen4_dflash2_aux_blocks(1)
NUM_BLOCKS_32K = qwen4_num_blocks(QWEN4_TARGET_BLOCKS_32K, 1)
NUM_BLOCKS_128K = qwen4_num_blocks(QWEN4_TARGET_BLOCKS_128K, 1)
NUM_BLOCKS_256K = qwen4_num_blocks(QWEN4_TARGET_BLOCKS_256K, 1)
NUM_BLOCKS_256K_B2 = qwen4_num_blocks(QWEN4_TARGET_BLOCKS_256K, 2)
NUM_BLOCKS_256K_B4 = qwen4_num_blocks(QWEN4_TARGET_BLOCKS_256K, 4)
NUM_BLOCKS_256K_B8 = qwen4_num_blocks(QWEN4_TARGET_BLOCKS_256K, 8)


def compute_dflash2_reserved_blocks(
    arch: gb.TargetArchSpec | None = None,
    dflash_arch: gb.DFlashArchSpec | None = None,
    *,
    block_size: int = 256,
    max_batch: int = 1,
    dflash2_max_snapshots: int = 1,
) -> int:
    return gb.compute_dflash2_reserved_blocks(
        arch, dflash_arch, block_size=block_size, max_batch=max_batch, dflash2_max_snapshots=dflash2_max_snapshots
    )


INT3_DEQUANT_SESSION_OPTIONS = {
    "ep.cuda.qmoe_int_dequant_max_scratch_bytes": "2147483648",
    "ep.cuda.qmoe_row_tile_size": "8192",
}
RC5_PREFILL_CONFIG = {"chunk": 8192, "warmup_lengths": [8192, 2048, 512, 128, 37]}


def resolve_preset_spec(name: str) -> dict:
    canonical = PRESET_ALIASES.get(name, name)
    if canonical not in PRESETS:
        known = sorted(set(PRESETS) | set(PRESET_ALIASES))
        raise ValueError(f"Unknown preset {name!r}; choose from {known}")
    return dict(PRESETS[canonical])


def solve_optimal_partition_dp(
    cost_4: list[float] | tuple[float, ...],
    cost_3: list[float] | tuple[float, ...],
    cost_2: list[float] | tuple[float, ...],
    x: int,
    y: int,
    z: int,
) -> tuple[list[int], list[int], list[int]]:
    """Find exact partition (X, Y, Z) of {0..n-1} with |X|=x, |Y|=y, |Z|=z
    minimizing sum_{i in X} cost_4[i] + sum_{i in Y} cost_3[i] + sum_{i in Z} cost_2[i].
    """
    n = len(cost_4)
    if len(cost_3) != n or len(cost_2) != n:
        raise ValueError(f"cost arrays must have the same length, got {n}, {len(cost_3)}, {len(cost_2)}")
    if x < 0 or y < 0 or z < 0 or x + y + z != n:
        raise ValueError(f"Invalid QMoE layer counts (x={x}, y={y}, z={z}) for {n} layers (must sum to {n})")

    inf = 1e30
    dp = np.full((n + 1, x + 1, z + 1), inf, dtype=np.float64)
    choice = np.zeros((n + 1, x + 1, z + 1), dtype=np.int8)
    dp[0, 0, 0] = 0.0

    for i in range(n):
        c4, c3, c2 = float(cost_4[i]), float(cost_3[i]), float(cost_2[i])
        for cx in range(min(i, x) + 1):
            for cz in range(min(i - cx, z) + 1):
                cur = dp[i, cx, cz]
                if cur >= inf * 0.5:
                    continue
                cy = i - cx - cz
                if cy + 1 <= y and cur + c3 < dp[i + 1, cx, cz]:
                    dp[i + 1, cx, cz] = cur + c3
                    choice[i + 1, cx, cz] = 3
                if cx + 1 <= x and cur + c4 < dp[i + 1, cx + 1, cz]:
                    dp[i + 1, cx + 1, cz] = cur + c4
                    choice[i + 1, cx + 1, cz] = 4
                if cz + 1 <= z and cur + c2 < dp[i + 1, cx, cz + 1]:
                    dp[i + 1, cx, cz + 1] = cur + c2
                    choice[i + 1, cx, cz + 1] = 2

    layers_4: list[int] = []
    layers_3: list[int] = []
    layers_2: list[int] = []
    cx, cz = x, z
    for i in range(n, 0, -1):
        ch = int(choice[i, cx, cz])
        layer = i - 1
        if ch == 4:
            layers_4.append(layer)
            cx -= 1
        elif ch == 2:
            layers_2.append(layer)
            cz -= 1
        else:
            layers_3.append(layer)
    return sorted(layers_4), sorted(layers_3), sorted(layers_2)


def _load_kl_tables(
    num_layers: int = 48,
    study_json: Path | None = None,
    *,
    fp32_gdn: bool = False,
) -> dict[str, list[float]]:
    if study_json is not None:
        study = json.loads(Path(study_json).read_text())
        if "s4_to_3" in study:
            c3_b64 = [float(study["s4_to_3"][i]["kl_mean"]) for i in range(num_layers)]
            c3_b32 = list(c3_b64)
            c2_b64 = [float(study["s4_to_2"][i]["kl_mean"]) for i in range(num_layers)]
            c2_b32 = list(c2_b64)
            kl3_ref = float(study["uniform_results"]["uniform_int3_b64"]["kl_mean"])
            kl2_ref = float(study["uniform_results"]["uniform_int2_b64"]["kl_mean"])
            m3_4 = [float(study["s3_to_4"][i]["kl_mean"]) - kl3_ref for i in range(num_layers)]
            m3_2_b64 = [float(study["s3_to_2"][i]["kl_mean"]) - kl3_ref for i in range(num_layers)]
            m3_2_b32 = list(m3_2_b64)
            m2_4 = [float(study["s2_to_4"][i]["kl_mean"]) - kl2_ref for i in range(num_layers)]
            m2_3 = [float(study["s2_to_3"][i]["kl_mean"]) - kl2_ref for i in range(num_layers)]
            return {
                "c3_b64": c3_b64,
                "c3_b32": c3_b32,
                "c2_b64": c2_b64,
                "c2_b32": c2_b32,
                "m3_4": m3_4,
                "m3_2_b64": m3_2_b64,
                "m3_2_b32": m3_2_b32,
                "m2_4": m2_4,
                "m2_3": m2_3,
            }
        c3_b64 = [float(study["single_from_int4"]["int3_b64"][i]["kl_mean"]) for i in range(num_layers)]
        c3_b32 = [float(study["single_from_int4"]["int3_b32"][i]["kl_mean"]) for i in range(num_layers)]
        c2_b64 = [float(study["single_from_int4"]["int2_b64"][i]["kl_mean"]) for i in range(num_layers)]
        c2_b32 = [float(study["single_from_int4"]["int2_b32"][i]["kl_mean"]) for i in range(num_layers)]
        kl3_ref = float(study["uniform_results"]["uniform_int3_b64"]["kl_mean"])
        m3_4 = [float(study["single_from_int3_b64"]["to_int4_b32"][i]["kl_mean"]) - kl3_ref for i in range(num_layers)]
        m3_2_b64 = [
            float(study["single_from_int3_b64"]["to_int2_b64"][i]["kl_mean"]) - kl3_ref for i in range(num_layers)
        ]
        m3_2_b32 = [
            float(study["single_from_int3_b64"]["to_int2_b32"][i]["kl_mean"]) - kl3_ref for i in range(num_layers)
        ]
        low_path = Path(study_json).parent / "qmoe_2b0_2b5_kl_study_results.json"
        if "single_from_int2_b64" in study:
            s2 = study["single_from_int2_b64"]
            kl2_ref = float(study["uniform_results"]["uniform_int2_b64"]["kl_mean"])
            m2_4 = [float(s2["to_int4_b32"][i]["kl_mean"]) - kl2_ref for i in range(num_layers)]
            m2_3 = [float(s2["to_int3_b64"][i]["kl_mean"]) - kl2_ref for i in range(num_layers)]
        elif low_path.exists():
            low_study = json.loads(low_path.read_text())
            s2 = low_study["single_from_int2_b64"]
            kl2_ref = float(study["uniform_results"]["uniform_int2_b64"]["kl_mean"])
            m2_4 = [float(s2["to_int4_b32"][i]["kl_mean"]) - kl2_ref for i in range(num_layers)]
            m2_3 = [float(s2["to_int3_b64"][i]["kl_mean"]) - kl2_ref for i in range(num_layers)]
        else:
            m2_4 = list(KL_MARGINAL_2_TO_4_B32[:num_layers])
            m2_3 = list(KL_MARGINAL_2_TO_3_B64[:num_layers])
        return {
            "c3_b64": c3_b64,
            "c3_b32": c3_b32,
            "c2_b64": c2_b64,
            "c2_b32": c2_b32,
            "m3_4": m3_4,
            "m3_2_b64": m3_2_b64,
            "m3_2_b32": m3_2_b32,
            "m2_4": m2_4,
            "m2_3": m2_3,
        }

    def _fit(seq: tuple[float, ...]) -> list[float]:
        if num_layers <= len(seq):
            return list(seq[:num_layers])
        return [seq[i % len(seq)] for i in range(num_layers)]

    if fp32_gdn:
        return {
            "c3_b64": _fit(KL_SINGLE_INT3_B64_FP32),
            "c3_b32": _fit(KL_SINGLE_INT3_B64_FP32),
            "c2_b64": _fit(KL_SINGLE_INT2_B64_FP32),
            "c2_b32": _fit(KL_SINGLE_INT2_B64_FP32),
            "m3_4": _fit(KL_MARGINAL_3_TO_4_B32_FP32),
            "m3_2_b64": _fit(KL_MARGINAL_3_TO_2_B64_FP32),
            "m3_2_b32": _fit(KL_MARGINAL_3_TO_2_B64_FP32),
            "m2_4": _fit(KL_MARGINAL_2_TO_4_B32_FP32),
            "m2_3": _fit(KL_MARGINAL_2_TO_3_B64_FP32),
        }

    return {
        "c3_b64": _fit(KL_SINGLE_INT3_B64),
        "c3_b32": _fit(KL_SINGLE_INT3_B32),
        "c2_b64": _fit(KL_SINGLE_INT2_B64),
        "c2_b32": _fit(KL_SINGLE_INT2_B32),
        "m3_4": _fit(KL_MARGINAL_3_TO_4_B32),
        "m3_2_b64": _fit(KL_MARGINAL_3_TO_2_B64),
        "m3_2_b32": _fit(KL_MARGINAL_3_TO_2_B32),
        "m2_4": _fit(KL_MARGINAL_2_TO_4_B32),
        "m2_3": _fit(KL_MARGINAL_2_TO_3_B64),
    }


def select_qmoe_layers_by_kl(
    x: int,
    y: int,
    z: int,
    *,
    kl_mode: str = "auto",
    bs3: int = 64,
    bs2: int = 64,
    num_layers: int = 48,
    study_json: Path | None = None,
) -> tuple[list[int], list[int], list[int], str]:
    """Partition `num_layers` QMoE layers into `x` INT4, `y` INT3, and `z` INT2 layers using KL similarity/divergence.

    Returns `(int4_layers, int3_layers, int2_layers, resolved_kl_mode)`.
    """
    if kl_mode not in KL_MODES:
        raise ValueError(f"Unknown kl_mode {kl_mode!r}; expected one of {KL_MODES}")
    if x < 0 or y < 0 or z < 0 or x + y + z != num_layers:
        raise ValueError(
            f"QMoE layer counts must be non-negative and sum to {num_layers}, got x={x}, y={y}, z={z} (sum={x + y + z})"
        )

    use_fp32_gdn = kl_mode.endswith("_fp32")
    resolved = kl_mode
    if resolved in ("auto", "auto_fp32"):
        sfx = "_fp32" if use_fp32_gdn else ""
        if z == 0:
            resolved = "rank" + sfx
        elif z < max(1, int(0.6 * num_layers)):
            resolved = "dp3" + sfx
        elif z < max(2, int(0.82 * num_layers)):
            resolved = "dp23" + sfx
        else:
            resolved = "dp2" + sfx

    base_mode = resolved.removesuffix("_fp32")
    if base_mode == "rank":
        ref_ranked = RANKED_SENSITIVE_LAYERS_FP32 if use_fp32_gdn else RANKED_SENSITIVE_LAYERS
        if num_layers == len(ref_ranked) and study_json is None:
            ranked = list(ref_ranked)
        else:
            tables = _load_kl_tables(num_layers=num_layers, study_json=study_json, fp32_gdn=use_fp32_gdn)
            key = "c2_b64" if z > 0 else ("c3_b32" if bs3 == 32 else "c3_b64")
            ranked = [i for i, _ in sorted(enumerate(tables[key]), key=lambda t: t[1], reverse=True)]
        layers_4 = sorted(ranked[:x])
        layers_3 = sorted(ranked[x : x + y])
        layers_2 = sorted(ranked[x + y :])
        return layers_4, layers_3, layers_2, resolved

    tables = _load_kl_tables(num_layers=num_layers, study_json=study_json, fp32_gdn=use_fp32_gdn)
    zeros = [0.0] * num_layers
    if base_mode == "dp4":
        c3 = tables["c3_b32"] if bs3 == 32 else tables["c3_b64"]
        c2 = tables["c2_b32"] if bs2 == 32 else tables["c2_b64"]
        layers_4, layers_3, layers_2 = solve_optimal_partition_dp(zeros, c3, c2, x, y, z)
    elif base_mode == "dp3":
        m3_2 = tables["m3_2_b32"] if bs2 == 32 else tables["m3_2_b64"]
        layers_4, layers_3, layers_2 = solve_optimal_partition_dp(tables["m3_4"], zeros, m3_2, x, y, z)
    elif base_mode == "dp2":
        layers_4, layers_3, layers_2 = solve_optimal_partition_dp(tables["m2_4"], tables["m2_3"], zeros, x, y, z)
    elif base_mode == "dp23":
        m3_4 = tables["m3_4"]
        m3_2 = tables["m3_2_b32"] if bs2 == 32 else tables["m3_2_b64"]
        m2_4 = tables["m2_4"]
        m2_3 = tables["m2_3"]
        if use_fp32_gdn and (y + z) > 0:
            w2 = float(z) / float(y + z)
            w3 = float(y) / float(y + z)
        else:
            w2 = 0.5
            w3 = 0.5
        b23_4 = [w3 * m3_4[i] + w2 * (m2_4[i] - m2_3[i]) for i in range(num_layers)]
        b23_2 = [w3 * m3_2[i] + w2 * (0.0 - m2_3[i]) for i in range(num_layers)]
        layers_4, layers_3, layers_2 = solve_optimal_partition_dp(b23_4, zeros, b23_2, x, y, z)
    else:
        raise ValueError(f"Unhandled kl_mode: {resolved}")
    return layers_4, layers_3, layers_2, resolved


def compute_size_info(
    x: int,
    y: int,
    z: int,
    bs4: int = 32,
    bs3: int = 64,
    bs2: int = 64,
    num_layers: int = 48,
) -> dict:
    if x + y + z != num_layers:
        raise ValueError(f"x + y + z must equal {num_layers}, got {x + y + z}")
    num_experts = 512
    fc1_n, fc1_k = 1280, 2560
    fc2_n, fc2_k = 2560, 640
    weights_per_layer = num_experts * (fc1_n * fc1_k + fc2_n * fc2_k)
    w_bytes = weights_per_layer * (4 * x + 3 * y + 2 * z) // 8
    s_elems_base = num_experts * (fc1_n * fc1_k + fc2_n * fc2_k)
    s_bytes = x * (s_elems_base // bs4) * 2 + y * (s_elems_base // bs3) * 2 + z * (s_elems_base // bs2) * 2
    qmoe_bytes = w_bytes + s_bytes
    non_qmoe_bytes = 58_016_268_944
    total_bytes = qmoe_bytes + non_qmoe_bytes
    int3_b32_qmoe_bytes = num_layers * (weights_per_layer * 3 // 8 + (s_elems_base // 32) * 2)
    int3_b64_qmoe_bytes = num_layers * (weights_per_layer * 3 // 8 + (s_elems_base // 64) * 2)
    return {
        "x_int4": x,
        "y_int3": y,
        "z_int2": z,
        "bit_sum": 4 * x + 3 * y + 2 * z,
        "avg_bits": round((4 * x + 3 * y + 2 * z) / float(num_layers), 4),
        "bs4": bs4,
        "bs3": bs3,
        "bs2": bs2,
        "qmoe_weights_gib": round(w_bytes / 2**30, 3),
        "qmoe_scales_gib": round(s_bytes / 2**30, 3),
        "qmoe_total_gib": round(qmoe_bytes / 2**30, 3),
        "total_pkg_gib": round(total_bytes / 2**30, 3),
        "saved_gib_vs_int3_b32": round((int3_b32_qmoe_bytes - qmoe_bytes) / 2**30, 3),
        "saved_gib_vs_int3_b64": round((int3_b64_qmoe_bytes - qmoe_bytes) / 2**30, 3),
    }


# ---------------------------------------------------------------------------
# Weight Quantization, SM80 Prepacking, PLE Shards & External Data Writers
# ---------------------------------------------------------------------------


def _preprocess_weights_for_mixed_gemm_torch(tensor: torch.Tensor, bits: int, sm: int = 80) -> torch.Tensor:
    bits_a = 16
    bits_b = 4 if bits == 4 else 8
    if tensor.dim() == 2:
        tensor = tensor.unsqueeze(0)

    permutation_map = {
        "16_8": [0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15],
        "16_4": [
            0,
            1,
            8,
            9,
            16,
            17,
            24,
            25,
            2,
            3,
            10,
            11,
            18,
            19,
            26,
            27,
            4,
            5,
            12,
            13,
            20,
            21,
            28,
            29,
            6,
            7,
            14,
            15,
            22,
            23,
            30,
            31,
        ],
    }
    mma_shape_n = 8
    b_rows_per_mma = 8 * 16 // bits_b

    num_experts, num_rows, num_cols = tensor.shape[0], tensor.shape[1], tensor.shape[2]
    if num_rows % b_rows_per_mma != 0 or num_cols % mma_shape_n != 0:
        raise ValueError(f"Incompatible shape ({num_rows}, {num_cols}) for bits={bits_b}")

    if sm < 100:
        pmap = permutation_map[f"{bits_a}_{bits_b}"]
        row_idx = [(r // b_rows_per_mma) * b_rows_per_mma + pmap[r % b_rows_per_mma] for r in range(num_rows)]
        tensor = tensor[:, row_idx, :]

    original_shape = tensor.shape
    if bits_b == 4:
        u = tensor.view(torch.uint8)
        high = (u >> 4).permute(0, 2, 1).unsqueeze(2)
        low = ((u << 4) >> 4).permute(0, 2, 1).unsqueeze(2)
        merged = torch.cat([low, high], dim=2).reshape(u.shape[0], -1, u.shape[1])
        merged = merged[:, :, 0::2] + merged[:, :, 1::2] * 16
        tensor = merged.view(torch.int8).reshape(original_shape)
    else:
        tensor = tensor.permute(0, 2, 1).reshape(original_shape)

    interleave = bits_a // bits_b
    if interleave > 1 and sm < 90:
        rows_per_tile = 128 * 8 // bits_a
        elts_in_int32 = 32 // bits_b
        tensor = tensor.reshape(
            num_experts, -1, interleave, num_rows // rows_per_tile, rows_per_tile * 4 // elts_in_int32
        )
        tensor = tensor.permute(0, 1, 3, 2, 4).reshape(original_shape)

    if bits_b == 8:
        t = tensor.to(torch.int16)
        t += -256 * (t > 127).to(torch.int16) + 128
        t = t.reshape(-1, 4)[:, [0, 2, 1, 3]].reshape(original_shape)
        tensor = t.to(torch.uint8).view(torch.int8)
    else:
        u = tensor.view(torch.uint8)
        high = (u >> 4).unsqueeze(-1)
        low = ((u << 4) >> 4).unsqueeze(-1)
        merged = torch.cat([low, high], dim=-1).reshape(u.shape[0], u.shape[1], -1)
        merged = merged.reshape(-1, 8)[:, [0, 2, 4, 6, 1, 3, 5, 7]].reshape(merged.shape)
        merged = merged.to(torch.int16)
        merged += -16 * (merged > 7).to(torch.int16) + 8
        merged = merged[:, :, 0::2] + merged[:, :, 1::2] * 16
        tensor = merged.to(torch.uint8).view(torch.int8)

    return tensor.contiguous()


@torch.no_grad()
def fast_quant_prepack_batch(
    weights_bf16: torch.Tensor,
    bits: int,
    block_size: int = 32,
    is_qmoe: bool = False,
    device: str | torch.device | None = None,
    search_scales: bool = False,
    feedback: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact SM80 CutlassFpAIntB / QMoE blockwise symmetric quantizer + prepacker.

    search_scales picks the scale of each block by its squared error instead of from its largest value. With feedback, the
    feedback_factor of the inputs of a 2D weight, the search is part of a rounding that compensates its errors.
    """
    orig_shape = weights_bf16.shape
    if weights_bf16.ndim == 2:
        weights_bf16 = weights_bf16.unsqueeze(0)
    num_experts, rows, cols = weights_bf16.shape
    if cols % block_size != 0 or cols % 64 != 0:
        raise ValueError(f"Invalid K={cols} for block_size={block_size}")
    if device is not None:
        dev: str | torch.device = device
    elif weights_bf16.is_cuda:
        dev = weights_bf16.device
    else:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    w = weights_bf16.to(device=dev, dtype=torch.bfloat16)

    qmax = float((1 << (bits - 1)) - 1)
    qmin = -qmax if is_qmoe else -float(1 << (bits - 1))

    w_f32 = w.float().reshape(num_experts, rows, cols // block_size, block_size)
    if feedback is not None:
        q, scales_bf16 = round_with_feedback(w_f32.reshape(rows, cols), feedback.to(dev), qmin, qmax, block_size)
        scales_bf16 = scales_bf16.unsqueeze(0)
    elif search_scales:
        scales_bf16, q = best_scales(w_f32, qmin, qmax)
    else:
        scales_bf16 = (w_f32.abs().amax(dim=-1) / qmax).to(torch.bfloat16)
        scales_f32 = scales_bf16.float().unsqueeze(-1)
        q = torch.where(
            scales_f32 != 0,
            torch.round(w_f32 / scales_f32),
            torch.zeros_like(w_f32),
        )
        q = q.clamp(qmin, qmax)
    q_signed = q.to(torch.int16).reshape(num_experts, rows, cols)

    signed_t = q_signed.permute(0, 2, 1).contiguous()
    if bits == 4:
        packed_t = (
            ((signed_t[:, :, 0::2] & 0x0F) | ((signed_t[:, :, 1::2] & 0x0F) << 4)).to(torch.uint8).view(torch.int8)
        )
    else:
        packed_t = signed_t.to(torch.uint8).view(torch.int8)

    out_b = _preprocess_weights_for_mixed_gemm_torch(packed_t, bits=bits, sm=80).view(torch.uint8)
    packed_cols = rows * bits // 8

    if is_qmoe:
        out_b = out_b.reshape(num_experts, cols, packed_cols)
        return out_b.cpu(), scales_bf16.cpu()
    out_b = out_b.reshape(num_experts, rows, cols // 32, 32 * bits // 8)
    if len(orig_shape) == 2:
        out_b = out_b.squeeze(0)
        scales_bf16 = scales_bf16.squeeze(0)
    return out_b.cpu(), scales_bf16.cpu()


@torch.no_grad()
def prepack_qmoe_sm80_torch(q_signed: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack signed integer tensor `[E, N, K]` (`q_signed` in `[-2^(b-1), 2^(b-1)-1]`)
    into the SM80 CUTLASS `fpA_intB` layout `[E, K, N // (8 // bits)]` `uint8`.
    """
    if bits not in (2, 4):
        raise ValueError(f"prepack_qmoe_sm80_torch supports bits in (2, 4), got {bits}")
    num_experts, rows, cols = q_signed.shape
    pack_factor = 8 // bits
    if rows % 64 != 0 or cols % 64 != 0:
        raise ValueError(f"N ({rows}) and K ({cols}) must be multiples of 64")

    w_ekn = q_signed.permute(0, 2, 1).contiguous()
    # fmt: off
    if bits == 2:
        row_perm = torch.tensor(
            [
                0, 1, 8, 9, 16, 17, 24, 25, 32, 33, 40, 41, 48, 49, 56, 57,
                2, 3, 10, 11, 18, 19, 26, 27, 34, 35, 42, 43, 50, 51, 58, 59,
                4, 5, 12, 13, 20, 21, 28, 29, 36, 37, 44, 45, 52, 53, 60, 61,
                6, 7, 14, 15, 22, 23, 30, 31, 38, 39, 46, 47, 54, 55, 62, 63,
            ],
            device=q_signed.device,
            dtype=torch.long,
        )
    else:
        row_perm = torch.tensor(
            [
                0, 1, 8, 9, 16, 17, 24, 25, 2, 3, 10, 11, 18, 19, 26, 27,
                4, 5, 12, 13, 20, 21, 28, 29, 6, 7, 14, 15, 22, 23, 30, 31,
                32, 33, 40, 41, 48, 49, 56, 57, 34, 35, 42, 43, 50, 51, 58, 59,
                36, 37, 44, 45, 52, 53, 60, 61, 38, 39, 46, 47, 54, 55, 62, 63,
            ],
            device=q_signed.device,
            dtype=torch.long,
        )
    # fmt: on

    base = torch.arange(cols // 64, device=q_signed.device, dtype=torch.long).unsqueeze(1) * 64
    row_idx = (base + row_perm.unsqueeze(0)).reshape(-1)
    w_perm = w_ekn.index_select(1, row_idx)
    w_enk = w_perm.permute(0, 2, 1).contiguous()

    if bits == 2:
        u = (w_enk.to(torch.int16) + 2).to(torch.uint8)
        u16 = u.reshape(-1, 16)[:, [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15]].reshape(
            num_experts, rows, cols // 4, 4
        )
        packed = (u16[..., 0] | (u16[..., 1] << 2) | (u16[..., 2] << 4) | (u16[..., 3] << 6)).reshape(
            num_experts, cols, rows // 4
        )
        interleave = 8
    else:
        u = (w_enk.to(torch.int16) + 8).to(torch.uint8)
        u8 = u.reshape(-1, 8)[:, [0, 2, 4, 6, 1, 3, 5, 7]].reshape(num_experts, rows, cols // 2, 2)
        packed = (u8[..., 0] | (u8[..., 1] << 4)).reshape(num_experts, cols, rows // 2)
        interleave = 4

    rows_per_tile = 64
    bytes_per_tile = rows_per_tile // pack_factor
    packed = packed.reshape(num_experts, rows // interleave, interleave, cols // rows_per_tile, bytes_per_tile)
    return packed.permute(0, 1, 3, 2, 4).contiguous().reshape(num_experts, cols, rows // pack_factor)


@torch.no_grad()
def unpack_raw_int3_to_signed(packed_u8: torch.Tensor, num_experts: int, rows: int, cols: int) -> torch.Tensor:
    """Unpack raw INT3 `[E, N, K * 3 // 8]` `uint8` into signed `int16` `[E, N, K]` in `[-4, +3]`."""
    b = packed_u8.reshape(num_experts, rows, cols // 8, 3).to(torch.int32)
    w24 = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
    shifts = torch.tensor([0, 3, 6, 9, 12, 15, 18, 21], device=packed_u8.device, dtype=torch.int32)
    codes = (w24.unsqueeze(-1) >> shifts) & 0x7
    return (codes - 4).to(torch.int16).reshape(num_experts, rows, cols)


@torch.no_grad()
def unpack_sm80_int2_to_signed(packed_u8: torch.Tensor, num_experts: int, rows: int, cols: int) -> torch.Tensor:
    """Exact inverse of `prepack_qmoe_sm80_torch(q_signed, bits=2)`."""
    pack_factor = 4
    interleave = 8
    rows_per_tile = 64
    bytes_per_tile = rows_per_tile // pack_factor

    p = packed_u8.reshape(num_experts, rows // interleave, cols // rows_per_tile, interleave, bytes_per_tile)
    p = p.permute(0, 1, 3, 2, 4).contiguous().reshape(num_experts, rows, cols // 4)
    u16_perm = torch.stack([p & 0x3, (p >> 2) & 0x3, (p >> 4) & 0x3, (p >> 6) & 0x3], dim=-1).reshape(-1, 16)
    inv_col = torch.tensor(
        [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15], device=packed_u8.device, dtype=torch.long
    )
    u = u16_perm[:, inv_col].reshape(num_experts, rows, cols)
    w_perm = (u.to(torch.int16) - 2).permute(0, 2, 1).contiguous()
    # fmt: off
    row_perm = torch.tensor(
        [
            0, 1, 8, 9, 16, 17, 24, 25, 32, 33, 40, 41, 48, 49, 56, 57,
            2, 3, 10, 11, 18, 19, 26, 27, 34, 35, 42, 43, 50, 51, 58, 59,
            4, 5, 12, 13, 20, 21, 28, 29, 36, 37, 44, 45, 52, 53, 60, 61,
            6, 7, 14, 15, 22, 23, 30, 31, 38, 39, 46, 47, 54, 55, 62, 63,
        ],
        device=packed_u8.device,
        dtype=torch.long,
    )
    # fmt: on
    inv_row_perm = torch.argsort(row_perm)
    base = torch.arange(cols // 64, device=packed_u8.device, dtype=torch.long).unsqueeze(1) * 64
    inv_row_idx = (base + inv_row_perm.unsqueeze(0)).reshape(-1)
    return w_perm.index_select(1, inv_row_idx).permute(0, 2, 1).contiguous()


@torch.no_grad()
def quantize_and_pack_raw_qmoe(
    w_bf16: torch.Tensor,
    bits: int,
    block_size: int = 32,
    mode: str = "mse",
    sm80_prepack: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `w_bf16` `[E, N, K]` into `(packed_weights, scales_bf16)`."""
    num_experts, rows, cols = w_bf16.shape
    if cols % block_size != 0 or cols % 8 != 0:
        raise ValueError(f"K ({cols}) must be divisible by block_size ({block_size}) and 8")
    wf = w_bf16.float().reshape(num_experts, rows, cols // block_size, block_size)

    if mode == "sym_rtn":
        qmax = float((1 << (bits - 1)) - 1)
        qmin = -qmax
        amax = wf.abs().amax(dim=-1)
        scales_bf16 = (amax / qmax).to(torch.bfloat16)
    elif mode in ("asym_rtn", "mse"):
        qmin = -float(1 << (bits - 1))
        qmax = float((1 << (bits - 1)) - 1)
        neg_peak = (-wf).clamp(min=0.0).amax(dim=-1)
        pos_peak = wf.clamp(min=0.0).amax(dim=-1)
        raw_scale = torch.maximum(neg_peak / (-qmin), pos_peak / qmax)
        scales_bf16 = raw_scale.to(torch.bfloat16)
        if mode == "mse":
            best_scales = scales_bf16.clone()
            s_f32 = best_scales.float().unsqueeze(-1)
            q_init = torch.where(s_f32 > 0, torch.round(wf / s_f32), torch.zeros_like(wf)).clamp(qmin, qmax)
            best_err = ((wf - q_init * s_f32) ** 2).sum(dim=-1)
            for ratio in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 1.02, 1.05):
                cand_s = (raw_scale * ratio).to(torch.bfloat16)
                cs_f32 = cand_s.float().unsqueeze(-1)
                q_c = torch.where(cs_f32 > 0, torch.round(wf / cs_f32), torch.zeros_like(wf)).clamp(qmin, qmax)
                err = ((wf - q_c * cs_f32) ** 2).sum(dim=-1)
                improved = err < best_err
                best_err = torch.where(improved, err, best_err)
                best_scales = torch.where(improved, cand_s, best_scales)
            scales_bf16 = best_scales
    else:
        raise ValueError(f"Unknown mode: {mode}")

    s_f32 = scales_bf16.float().unsqueeze(-1)
    q = torch.where(s_f32 > 0, torch.round(wf / s_f32), torch.zeros_like(wf)).clamp(qmin, qmax)
    if sm80_prepack:
        q_signed = q.to(torch.int8).reshape(num_experts, rows, cols)
        packed = prepack_qmoe_sm80_torch(q_signed, bits=bits)
        return packed.cpu(), scales_bf16.contiguous().cpu()

    zero_offset = 1 << (bits - 1)
    codes = (q.to(torch.int16) + zero_offset).to(torch.uint8).reshape(num_experts, rows, cols)
    if bits == 2:
        c4 = codes.reshape(num_experts, rows, cols // 4, 4)
        packed = (c4[..., 0] | (c4[..., 1] << 2) | (c4[..., 2] << 4) | (c4[..., 3] << 6)).contiguous()
    elif bits == 4:
        c2 = codes.reshape(num_experts, rows, cols // 2, 2)
        packed = (c2[..., 0] | (c2[..., 1] << 4)).contiguous()
    elif bits == 3:
        c8 = codes.reshape(num_experts, rows, cols // 8, 8).to(torch.int32)
        w24 = (
            c8[..., 0]
            | (c8[..., 1] << 3)
            | (c8[..., 2] << 6)
            | (c8[..., 3] << 9)
            | (c8[..., 4] << 12)
            | (c8[..., 5] << 15)
            | (c8[..., 6] << 18)
            | (c8[..., 7] << 21)
        )
        b0 = (w24 & 0xFF).to(torch.uint8)
        b1 = ((w24 >> 8) & 0xFF).to(torch.uint8)
        b2 = ((w24 >> 16) & 0xFF).to(torch.uint8)
        packed = torch.stack([b0, b1, b2], dim=-1).reshape(num_experts, rows, cols * 3 // 8).contiguous()
    else:
        raise ValueError(f"Unsupported bits={bits}")

    return packed.cpu(), scales_bf16.contiguous().cpu()


def build_ple_int8(
    src_v12d_dir: Path,
    hf_dir: Path,
    out_dir: Path,
    *,
    num_files: int = 10,
    shard_align: int = PLE_SSD_ALIGN,
) -> dict:
    """Quantize FP8 PLE safetensors shards into `num_files` INT8 file(s) (`ple_int8.data` when `num_files=1`,
    or `ple/ple_int8_00..{N-1:02d}.data`), aligning each shard to `shard_align` bytes (default 64 KiB for
    SSD/MapViewOfFile/page alignment), and write `ple_table.txt`.
    """
    if not (1 <= num_files <= 128):
        raise ValueError(f"num_files must be between 1 and 128, got {num_files}")
    t0 = time.time()
    if num_files > 1:
        (out_dir / "ple").mkdir(parents=True, exist_ok=True)

    src_lines = (src_v12d_dir / "ple_table.txt").read_text().splitlines()
    new_lines: list[str] = []
    shard_entries: list[tuple[str, int, int]] = []
    for line in src_lines:
        if line.startswith("scale "):
            new_lines.append(f"scale -{PLE_INT8_SCALE:.12f}")
        elif line.startswith("shard "):
            parts = line.split()
            shard_entries.append((parts[1], int(parts[2]), int(parts[3])))
        else:
            new_lines.append(line)

    if len(shard_entries) != 128:
        raise ValueError(f"Expected 128 PLE shards, got {len(shard_entries)}")

    total_bytes = 0
    base_count, rem = divmod(128, num_files)
    file_ranges: list[tuple[int, int, int]] = []
    pos = 0
    for file_idx in range(num_files):
        cnt = base_count + (1 if file_idx < rem else 0)
        file_ranges.append((file_idx, pos, pos + cnt))
        pos += cnt
    for file_idx, start_idx, end_idx in file_ranges:
        rel_name = "ple_int8.data" if num_files == 1 else f"ple/ple_int8_{file_idx:02d}.data"
        cur_pos = 0
        with open(out_dir / rel_name, "wb") as cur_f:
            for idx in range(start_idx, end_idx):
                rel_path, offset, rows = shard_entries[idx]
                src_file = hf_dir / Path(rel_path).name
                if not src_file.exists():
                    src_file = src_v12d_dir / rel_path
                nbytes = rows * 160
                with open(src_file, "rb") as sf:
                    sf.seek(offset)
                    raw_fp8 = sf.read(nbytes)
                if len(raw_fp8) != nbytes:
                    raise RuntimeError(f"Short PLE read on {src_file}: got {len(raw_fp8)}, expected {nbytes}")
                u8 = torch.from_numpy(np.frombuffer(raw_fp8, dtype=np.uint8).copy())
                f32 = u8.view(torch.float8_e4m3fn).float()
                q_i8 = torch.clamp(torch.round(f32 / PLE_INT8_SCALE), -127.0, 127.0).to(torch.int8)
                out_bytes = q_i8.numpy().tobytes()

                aligned_off = align_up(cur_pos, shard_align)
                if aligned_off > cur_pos:
                    cur_f.write(b"\x00" * (aligned_off - cur_pos))
                    cur_pos = aligned_off
                cur_f.write(out_bytes)
                new_lines.append(f"shard {rel_name} {cur_pos} {rows}")
                cur_pos += len(out_bytes)
                total_bytes += len(out_bytes)
            tail_off = align_up(cur_pos, shard_align)
            if tail_off > cur_pos:
                cur_f.write(b"\x00" * (tail_off - cur_pos))

    (out_dir / "ple_table.txt").write_text("\n".join(new_lines) + "\n")
    return {
        "shards": len(shard_entries),
        "files": num_files,
        "bytes": total_bytes,
        "elapsed_s": round(time.time() - t0, 2),
    }


class ContribWeightWriter:
    """Appends converted tensors to `<out>/contrib_weights.data` at 4096-byte aligned offsets.

    With `reuse_data` the file starts as a hard link of an existing `contrib_weights.data` and new tensors are appended
    after its end in a private copy, so the reused package is never modified.
    """

    def __init__(self, src_dir: Path, out_dir: Path, reuse_data: Path | None = None) -> None:
        self.src_dir = src_dir
        self.out_dir = out_dir
        self.data_file_name = "contrib_weights.data"
        self.data_path = out_dir / self.data_file_name
        self.fh = None
        self.pos = 0
        self.closed = False
        self.cache: dict[tuple, dict] = {}
        self.data_path.unlink(missing_ok=True)
        if reuse_data is None:
            self.fh = open(self.data_path, "wb")  # noqa: SIM115
        else:
            os.link(reuse_data, self.data_path)
            self.pos = self.data_path.stat().st_size

    def close(self) -> None:
        self.closed = True
        if self.fh is not None:
            self.fh.close()
            self.fh = None
        if self.pos == 0 and self.data_path.exists():
            self.data_path.unlink()

    def _writable(self):
        if self.closed:
            raise ValueError("write to a closed ContribWeightWriter")
        if self.fh is None:
            private = self.data_path.with_name(self.data_file_name + ".tmp")
            shutil.copyfile(self.data_path, private)
            os.replace(private, self.data_path)
            self.fh = open(self.data_path, "ab")  # noqa: SIM115
            if self.fh.tell() != self.pos:
                raise RuntimeError(f"{self.data_path} has {self.fh.tell()} bytes, expected the reused {self.pos}")
        return self.fh

    def write_bytes(self, raw: bytes, dtype: int, dims: list[int]) -> dict:
        fh = self._writable()
        pad = align_up(self.pos) - self.pos
        if pad:
            fh.write(b"\x00" * pad)
            self.pos += pad
        off = self.pos
        fh.write(raw)
        self.pos += len(raw)
        return {
            "location": self.data_file_name,
            "offset": off,
            "length": len(raw),
            "dtype": dtype,
            "dims": list(dims),
        }


# ---------------------------------------------------------------------------
# RC5 Graph Surgery (SpeculativePrefixCommit, RouterGateUpProj, QMoE, Tiers)
# ---------------------------------------------------------------------------

SPC_NODE_NAME = "fold/SpeculativePrefixCommit"
SPC_OP_TYPE = "SpeculativePrefixCommit"
SPC_DOMAIN = "com.microsoft"
SPC_TAIL_DONE = "fold.tail_done"
SPC_CTL_IN = "fold.ctl"
SPC_CTX_COMMIT_IN = "fold.ctx_commit"
SPC_CTL_OUT = "fold.ctl_out"
SPC_CTX_COMMIT_OUT = "fold.ctx_commit_out"
SPC_REMOVED_GRAPH_INPUTS = ("fold.ctx_b",)
SPC_MANIFEST_VALUE = {
    "contract": "rc4 (ORT PR #33474)",
    "inputs": [
        "next_tokens",
        "input_ids",
        "validation.aggregate",
        SPC_CTL_IN,
        SPC_CTX_COMMIT_IN,
        "fold.ctx_a",
        "fold.ptrs",
    ],
    "outputs": [SPC_TAIL_DONE, SPC_CTL_OUT, SPC_CTX_COMMIT_OUT],
}


def ensure_rc5_speculative_prefix_commit(model: onnx.ModelProto, head_rows: int = 8) -> bool:
    """Ensure the graph uses the 7-input / 3-output `com.microsoft::SpeculativePrefixCommit` contract.
    Returns True if the node was upgraded, False if it was already on the RC4/RC5 contract or absent.
    """
    g = model.graph
    spc_nodes = [
        (idx, n)
        for idx, n in enumerate(g.node)
        if (n.op_type == SPC_OP_TYPE and n.domain == SPC_DOMAIN) or n.name == "fold/FoldMid2"
    ]
    if not spc_nodes:
        return False
    idx, old = spc_nodes[0]
    if (
        old.op_type == SPC_OP_TYPE
        and len(old.input) == 7
        and len(old.output) == 3
        and list(old.output) == [SPC_TAIL_DONE, SPC_CTL_OUT, SPC_CTX_COMMIT_OUT]
    ):
        return False

    attrs = {a.name: helper.get_attribute_value(a) for a in old.attribute}
    rows = int(attrs.get("head_rows", head_rows))
    src_inputs = list(old.input)[:8]
    keep_inputs = [src_inputs[i] for i in (0, 1, 2, 3, 4, 5, 7)]
    new_node = helper.make_node(
        SPC_OP_TYPE,
        keep_inputs,
        [SPC_TAIL_DONE, SPC_CTL_OUT, SPC_CTX_COMMIT_OUT],
        name=SPC_NODE_NAME,
        domain=SPC_DOMAIN,
        head_rows=rows,
    )
    g.node[idx].CopyFrom(new_node)

    in_by_name = {i.name: i for i in g.input}
    kept_in = [i for i in g.input if i.name not in SPC_REMOVED_GRAPH_INPUTS]
    if len(kept_in) != len(g.input):
        del g.input[:]
        g.input.extend(kept_in)

    outs = list(g.output)
    out_names = [o.name for o in outs]
    if SPC_TAIL_DONE in out_names:
        new_outs = []
        for out_name, in_name in ((SPC_CTL_OUT, SPC_CTL_IN), (SPC_CTX_COMMIT_OUT, SPC_CTX_COMMIT_IN)):
            if out_name not in out_names and in_name in in_by_name:
                vi = onnx.ValueInfoProto()
                vi.CopyFrom(in_by_name[in_name])
                vi.name = out_name
                new_outs.append(vi)
        if new_outs:
            pos = out_names.index(SPC_TAIL_DONE) + 1
            outs[pos:pos] = new_outs
            del g.output[:]
            g.output.extend(outs)
    return True


def fuse_router_gate_up_proj(model: onnx.ModelProto) -> int:
    """Fuse `MatMul + Split + SwiGLU` of each MoE layer's router/shared-expert prefix into `com.microsoft::RouterGateUpProj`.
    Idempotent: returns the number of newly fused layers (0 if already fused).
    """
    graph = model.graph
    consts = {i.name: i for i in graph.initializer}
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for n in graph.node:
        for inp in n.input:
            consumers.setdefault(inp, []).append(n)
    producers = {o: n for n in graph.node for o in n.output}

    replaced = 0
    drop: set[int] = set()
    fused_at: dict[int, onnx.NodeProto] = {}
    for split in graph.node:
        if split.op_type != "Split" or not split.name.endswith("SplitRouterSwishMul/Split"):
            continue
        matmul = producers.get(split.input[0])
        if matmul is None or matmul.op_type != "MatMul" or len(consumers.get(split.input[0], [])) != 1:
            continue
        sizes_init = consts.get(split.input[1]) if len(split.input) > 1 else None
        if sizes_init is None:
            continue
        sizes = numpy_helper.to_array(sizes_init).tolist()
        if len(sizes) != 2 or sizes[1] % 2:
            continue
        router, _gate_up = sizes
        gate_up_users = consumers.get(split.output[1], [])
        if len(gate_up_users) != 1 or gate_up_users[0].op_type != "SwiGLU":
            continue
        swiglu = gate_up_users[0]
        if len(swiglu.input) > 1 and swiglu.input[1]:
            continue
        sw_attrs = {a.name: helper.get_attribute_value(a) for a in swiglu.attribute}
        fused = helper.make_node(
            "RouterGateUpProj",
            [matmul.input[0], matmul.input[1]],
            [split.output[0], swiglu.output[0]],
            name=matmul.name.replace("MatMulBf16", "RouterGateUpProj"),
            domain="com.microsoft",
            router_size=int(router),
            activation="swiglu",
            limit=float(sw_attrs.get("limit", 0.0)),
            activation_alpha=float(sw_attrs.get("activation_alpha", 1.0)),
            activation_beta=float(sw_attrs.get("activation_beta", 0.0)),
        )
        fused_at[id(matmul)] = fused
        drop.update([id(split), id(swiglu)])
        replaced += 1

    if replaced:
        nodes = [fused_at.get(id(n), n) for n in graph.node if id(n) not in drop]
        del graph.node[:]
        graph.node.extend(nodes)
    return replaced


# ---------------------------------------------------------------------------
# QMoE Offload Contract Checks, Popularity Profile & Runtime Profiles
# ---------------------------------------------------------------------------


def qmoe_nodes(model: onnx.ModelProto) -> list[onnx.NodeProto]:
    return [n for n in model.graph.node if n.domain == "com.microsoft" and n.op_type == "QMoE"]


def qmoe_attribute(node: onnx.NodeProto, name: str, default):
    for attribute in node.attribute:
        if attribute.name == name:
            value = helper.get_attribute_value(attribute)
            return value.decode() if isinstance(value, bytes) else value
    return default


def node_label(name: str, ordinal: int) -> str:
    return repr(name) if name else f"<unnamed #{ordinal}>"


def parse_layer_index(name: str) -> int | None:
    """Mirrors `MoeOffloadSessionPolicy::TryExtractLayerIndexFromName`: digits after 'layers.', 'layer.' or 'blocks.'."""
    for prefix in ("layers.", "layer.", "blocks."):
        search_from = 0
        while search_from < len(name):
            position = name.find(prefix, search_from)
            if position < 0:
                break
            end = position + len(prefix)
            digits_end = end
            while digits_end < len(name) and name[digits_end] in "0123456789":
                digits_end += 1
            if digits_end > end:
                value = int(name[end:digits_end])
                if value > 2**31 - 1:
                    return None
                following = name[digits_end] if digits_end < len(name) else ""
                if not following or not (following.isascii() and following.isalnum()):
                    return value
            search_from = end
    return None


def qmoe_offload_problems(node: onnx.NodeProto, constants: dict[str, onnx.TensorProto]) -> list[str]:
    """List any reasons the ORT QMoE offload backend rejects `node` (empty list = eligible for offload)."""
    problems: list[str] = []

    def slot(index: int) -> str:
        return node.input[index] if index < len(node.input) else ""

    quant_type = qmoe_attribute(node, "quant_type", "int")
    bits = qmoe_attribute(node, "expert_weight_bits", 4)
    fc1_bits = qmoe_attribute(node, "fc1_expert_weight_bits", bits)
    fc2_bits = qmoe_attribute(node, "fc2_expert_weight_bits", bits)
    block_size = qmoe_attribute(node, "block_size", -1)
    prepacked = qmoe_attribute(node, "weights_prepacked", -1)
    nvfp4_row_major = quant_type == "nvfp4" and prepacked == 1
    int4_prepacked = quant_type == "int" and bits == fc1_bits == fc2_bits == 4 and prepacked != 0 and block_size == 32
    int3_raw = (
        quant_type == "int" and bits == fc1_bits == fc2_bits == 3 and prepacked == 0 and block_size in (32, 64, 128)
    )
    int2_prepacked = (
        quant_type == "int" and bits == fc1_bits == fc2_bits == 2 and prepacked != 0 and block_size in (32, 64, 128)
    )
    if quant_type == "nvfp4" and block_size not in (-1, 16):
        problems.append(f"block_size={block_size}: quant_type='nvfp4' takes block_size 16")
    if not (nvfp4_row_major or int4_prepacked or int3_raw or int2_prepacked):
        problems.append(
            f"quant_type={quant_type!r} expert_weight_bits={bits} block_size={block_size} weights_prepacked={prepacked} "
            "is not NVFP4 with weights_prepacked=1, INT4 with block_size=32 and prepacked weights, raw INT3, "
            "or prepacked INT2"
        )
    elif not (bits == 4 or int3_raw or int2_prepacked):
        problems.append(f"expert_weight_bits={bits} must be 4 for NVFP4")

    activation = qmoe_attribute(node, "activation_type", "relu")
    swiglu_fusion = qmoe_attribute(node, "swiglu_fusion", 0)
    if activation != "swiglu" or swiglu_fusion not in (0, 1):
        problems.append(
            f"activation_type={activation!r} swiglu_fusion={swiglu_fusion}: only swiglu with swiglu_fusion 0 or 1 is offloaded"
        )
    if qmoe_attribute(node, "use_sparse_mixer", 0) == 1:
        problems.append("use_sparse_mixer=1 is not offloaded")

    unsupported = [index for index in UNSUPPORTED_OFFLOAD_INPUTS if slot(index)]
    if unsupported:
        problems.append(f"inputs {unsupported} are not supported by the offload backend")

    not_constant = [index for index in OFFLOAD_WEIGHT_INPUTS if slot(index) not in constants]
    if not_constant:
        problems.append(f"inputs {not_constant} (expert weights and scales) must be constant graph initializers")
    else:
        for index in (2, 5):
            rank = len(constants[slot(index)].dims)
            if rank != 3:
                problems.append(f"input {index} has rank {rank}, expected 3 (experts x rows x columns)")
    if quant_type == "nvfp4":
        missing = [index for index in NVFP4_GLOBAL_SCALE_INPUTS if slot(index) not in constants]
        if missing:
            problems.append(
                f"NVFP4 needs the constant global scales {list(NVFP4_GLOBAL_SCALE_INPUTS)}, missing {missing}"
            )
    return problems


def prepare_qmoe_for_offload(model: onnx.ModelProto) -> dict:
    """Clear optional `router_weights` (input 14) on all `com.microsoft::QMoE` nodes and validate offload eligibility."""
    graph_inputs = {value.name for value in model.graph.input}
    constants = {
        init.name: init for init in model.graph.initializer if model.ir_version < 4 or init.name not in graph_inputs
    }
    nodes = qmoe_nodes(model)
    cleared = 0
    for node in nodes:
        if len(node.input) > ROUTER_WEIGHTS_INPUT and node.input[ROUTER_WEIGHTS_INPUT]:
            node.input[ROUTER_WEIGHTS_INPUT] = ""
            cleared += 1
        while len(node.input) > 7 and not node.input[-1]:
            node.input.pop()
    rejected = {}
    for ordinal, node in enumerate(nodes):
        problems = qmoe_offload_problems(node, constants)
        if problems:
            rejected[ordinal] = problems
    return {"nodes": [node.name for node in nodes], "router_weights_cleared": cleared, "rejected": rejected}


def load_expert_profile_plan(
    profile_path: Path,
    num_layers: int = 48,
    num_experts: int = 512,
    total_slots: int = 960,
    min_slots_per_layer: int = 4,
    uniform: bool = False,
) -> dict[int, list[int]]:
    """Load an STRP v1 `expert-profile.bin` and pick the hottest experts of every layer, `total_slots` in total."""
    if num_layers <= 0 or num_experts <= 0:
        raise ValueError(f"num_layers and num_experts must be positive, got {num_layers} and {num_experts}")
    if total_slots < 0 or min_slots_per_layer < 0:
        raise ValueError(
            f"total_slots and min_slots_per_layer must not be negative: {total_slots}, {min_slots_per_layer}"
        )

    data = profile_path.read_bytes()
    if len(data) < 24:
        raise ValueError(f"{profile_path} is {len(data)} bytes, shorter than the 24-byte STRP header")
    magic, version, hdr_layers, hdr_experts, _slots, n_ranked = struct.unpack_from("<IIIIII", data, 0)
    if magic != STRP_MAGIC or version != 1:
        raise ValueError(f"Invalid STRP header in {profile_path}: magic=0x{magic:08x}, version={version}")
    if hdr_layers != num_layers or hdr_experts != num_experts:
        raise ValueError(
            f"Profile {profile_path} is for ({hdr_layers} layers, {hdr_experts} experts), "
            f"expected ({num_layers}, {num_experts})"
        )
    # Each ranked entry is a (layer, expert) pair of uint16 values, as read by the QMoE offload planner.
    expected_bytes = 24 + n_ranked * 4
    if len(data) < expected_bytes:
        raise ValueError(
            f"Profile {profile_path} is truncated: {len(data)} bytes, header declares {n_ranked} entries ({expected_bytes} bytes)"
        )

    entries = np.frombuffer(data, dtype=np.uint16, count=n_ranked * 2, offset=24).reshape(n_ranked, 2)
    by_layer: dict[int, list[int]] = {i: [] for i in range(num_layers)}
    seen_in_layer: dict[int, set[int]] = {i: set() for i in range(num_layers)}
    ordered_unique: list[tuple[int, int]] = []
    for row in entries:
        lay, exp = int(row[0]), int(row[1])
        if not (0 <= lay < num_layers and 0 <= exp < num_experts):
            raise ValueError(f"Profile {profile_path} has out-of-range (layer={lay}, expert={exp})")
        if exp not in seen_in_layer[lay]:
            seen_in_layer[lay].add(exp)
            by_layer[lay].append(exp)
            ordered_unique.append((lay, exp))

    if total_slots > len(ordered_unique):
        raise ValueError(
            f"total_slots ({total_slots}) exceeds the {len(ordered_unique)} unique ranked experts in {profile_path}"
        )

    if uniform:
        base_per_layer = total_slots // num_layers
        rem = total_slots % num_layers
        for i in range(num_layers):
            if len(by_layer[i]) < base_per_layer:
                raise ValueError(
                    f"layer {i} only ranks {len(by_layer[i])} experts in {profile_path}, fewer than the uniform share {base_per_layer}"
                )
        rank_of: dict[tuple[int, int], int] = {pair: idx for idx, pair in enumerate(ordered_unique)}
        candidates = [
            (rank_of[(i, by_layer[i][base_per_layer])], i)
            for i in range(num_layers)
            if len(by_layer[i]) > base_per_layer
        ]
        if len(candidates) < rem:
            raise ValueError(
                f"only {len(candidates)} layers have an expert beyond the uniform share {base_per_layer}, cannot place {rem} remainder slots"
            )
        candidates.sort()
        extra_layers = {i for _, i in candidates[:rem]}
        plan = {i: sorted(by_layer[i][: base_per_layer + (1 if i in extra_layers else 0)]) for i in range(num_layers)}
        return plan

    selected: dict[int, set[int]] = {i: set() for i in range(num_layers)}
    floor = min(min_slots_per_layer, total_slots // num_layers)
    for i in range(num_layers):
        for exp in by_layer[i][:floor]:
            selected[i].add(exp)

    cur_count = sum(len(s) for s in selected.values())
    for lay, exp in ordered_unique:
        if cur_count >= total_slots:
            break
        if exp not in selected[lay]:
            selected[lay].add(exp)
            cur_count += 1
    if cur_count != total_slots:
        raise ValueError(f"Profile {profile_path} filled {cur_count} slots, expected {total_slots}")
    return {i: sorted(selected[i]) for i in range(num_layers)}


def format_node_overrides(caps: dict[str, int]) -> str:
    entries = []
    for name, cap in caps.items():
        if not name or name != name.strip(" \t\n\v\f\r") or ";" in name or ":" in name:
            raise ValueError(f"node name {name!r} cannot appear in session.moe.offload.node_overrides")
        if not 0 <= cap <= 2**31 - 1:
            raise ValueError(f"resident slot cap {cap} of node {name!r} is outside 0..{2**31 - 1}")
        entries.append(f"{name}:max_resident_slots={cap}")
    return ";".join(entries)


def offload_session_options(
    mode: str,
    placement: str = "adaptive",
    device_expert_bytes: str | None = None,
    host_expert_bytes: str | None = None,
    popularity_file: str | None = None,
    node_overrides: str | None = None,
    peer_device_ids: str | None = None,
    peer_device_expert_bytes: str | None = None,
) -> dict[str, str]:
    if mode not in OFFLOAD_MODES:
        raise ValueError(f"offload mode {mode!r} is not one of {OFFLOAD_MODES}")
    if placement not in OFFLOAD_PLACEMENTS:
        raise ValueError(f"offload placement {placement!r} is not one of {OFFLOAD_PLACEMENTS}")
    options = {"mode": mode, "placement": placement, "cpu_execution": "auto"}
    optional = {
        "device_expert_bytes": device_expert_bytes,
        "host_expert_bytes": host_expert_bytes,
        "popularity_file": popularity_file,
        "node_overrides": node_overrides,
        "peer_device_ids": peer_device_ids,
        "peer_device_expert_bytes": peer_device_expert_bytes,
    }
    options.update({key: value for key, value in optional.items() if value})
    return {OFFLOAD_OPTION_PREFIX + key: value for key, value in options.items()}


def estimate_peak_vram_and_thresholds(
    x_int4: int = 48,
    y_int3: int = 0,
    z_int2: int = 0,
    bs4: int = 32,
    bs3: int = 64,
    bs2: int = 64,
    num_experts: int = 512,
    hidden_size: int = 2560,
    inter_size: int = 640,
) -> dict:
    """Compute per-model QMoE size, empirically calibrated 128K/256K peak VRAM, and runtime-profile VRAM thresholds."""
    return estimate_qmoe_peak_vram_and_thresholds(
        x_int4,
        y_int3,
        z_int2,
        bs4=bs4,
        bs3=bs3,
        bs2=bs2,
        hidden_size=hidden_size,
        inter_size=inter_size,
        num_experts=num_experts,
    )


def default_runtime_profiles(
    decoder_filename: str | None = "model.onnx",
    *,
    x_int4: int = 48,
    y_int3: int = 0,
    z_int2: int = 0,
    bs4: int = 32,
    bs3: int = 64,
    bs2: int = 64,
    popularity_file: str | None = EXPERT_PROFILE_NAME,
    num_experts: int = 512,
    hidden_size: int = 2560,
    inter_size: int = 640,
    reserved_blocks: int = DFLASH2_RESERVED_BLOCKS,
    reserved_blocks_by_batch: dict[int, int] | None = None,
    kv_cache_dtype: str = "int8",
    offload_decoder_filename: str | None = None,
    clean_package: bool = False,
) -> list[dict]:
    """Hardware-matched monotonic `runtime_profiles` sizing `num_blocks` (`256K B = 1..8`) and VRAM thresholds to the model's footprint."""
    profiles = default_qmoe_runtime_profiles(
        decoder_filename,
        x_int4=x_int4,
        y_int3=y_int3,
        z_int2=z_int2,
        bs4=bs4,
        bs3=bs3,
        bs2=bs2,
        num_experts=num_experts,
        hidden_size=hidden_size,
        inter_size=inter_size,
        reserved_blocks=reserved_blocks,
        reserved_blocks_by_batch=reserved_blocks_by_batch,
        kv_cache_dtype=kv_cache_dtype,
        offload_decoder_filename=offload_decoder_filename,
        popularity_file=popularity_file,
        clean_package=clean_package,
    )
    set_runtime_profiles_popularity_file(profiles, popularity_file)
    return profiles


def default_base_genai_config(
    arch: gb.TargetArchSpec = gb.DEFAULT_TARGET_ARCH,
    dflash_arch: gb.DFlashArchSpec = gb.DEFAULT_DFLASH_ARCH,
) -> dict:
    """Create the canonical Qwen3.8/Qwen4 RC5 `genai_config.json` structure from scratch."""
    engine_cfg = json.loads(json.dumps(DEFAULT_ENGINE_CONFIG))
    reserved_blocks = compute_dflash2_reserved_blocks(arch, dflash_arch)
    engine_cfg["dynamic_batching"]["num_blocks"] = 129 + reserved_blocks
    return {
        "model": {
            "bos_token_id": arch.bos_token_id,
            "eos_token_id": [248046, arch.eos_token_id],
            "pad_token_id": arch.eos_token_id,
            **PROTOCOL_BOUNDARY_TOKEN_IDS,
            "type": "qwen4_graph",
            "vocab_size": arch.vocab_size,
            "context_length": DEFAULT_MAX_CONTEXT_LENGTH,
            "decoder": {
                "filename": "model.onnx",
                "hidden_size": arch.hidden_size,
                "num_attention_heads": arch.num_attention_heads,
                "num_key_value_heads": arch.num_key_value_heads,
                "num_hidden_layers": arch.num_hidden_layers,
                "head_size": arch.head_dim,
                "session_options": {
                    "ep.cuda.fpa_intb_gemm": "1",
                    "ep.cuda.fpa_intb_gemv_wave_aware": "1",
                    "ep.cuda.fpa_intb_gemv_paired_k": "1",
                    "session.use_device_allocator_for_initializers": "1",
                    "ep.cuda.matmul_nbits_m_chunk_size": "2048",
                    "ep.cuda.enable_gemm_auto_tune": "1",
                    "ep.cuda.gemm_tactic_cache_to_model": "1",
                    "ep.cuda.fpa_intb_profile_m": "1,2,4,8,16,32,64,128,256,512,1024,2048",
                    "provider_options": [
                        {
                            "cuda": {
                                "enable_cuda_graph": "1",
                                "arena_extend_strategy": "kSameAsRequested",
                            }
                        }
                    ],
                },
            },
            "qwen4_graph": {
                "plane_library": PACKAGED_PLANE_LIBRARY,
                "ple_table": "ple_table.txt",
                "kv_capacity": 33032,
                "warmup": True,
                "mtp": {
                    "enabled": True,
                    "prefill_head": False,
                },
                "fold": {
                    "enabled": True,
                },
                "prefill": {
                    "weights_pool": "weights_pool.txt",
                    "enabled": True,
                    "chunk": 8192,
                    "warmup_lengths": [8192, 2048, 512, 128, 37],
                },
            },
            "embedding": {
                "filename": "embedding.onnx",
                "session_options": {
                    "intra_op_num_threads": 1,
                },
                "inputs": {
                    "input_ids": "input_ids",
                },
                "outputs": {
                    "inputs_embeds": "inputs_embeds",
                },
            },
            "dflash2": {
                "filename": "dflash2.onnx",
                "session_options": {
                    "ep.cuda.fpa_intb_gemm": "1",
                    "ep.cuda.fpa_intb_gemv_wave_aware": "1",
                    "ep.cuda.fpa_intb_gemv_paired_k": "1",
                    "session.use_device_allocator_for_initializers": "1",
                    "ep.cuda.matmul_nbits_m_chunk_size": "512",
                    "ep.cuda.enable_gemm_auto_tune": "1",
                    "ep.cuda.gemm_tactic_cache_to_model": "1",
                    "ep.cuda.fpa_intb_profile_m": "1,2,4,8,16,32,64,128,256,512",
                    "provider_options": [
                        {
                            "cuda": {
                                "enable_cuda_graph": "1",
                            }
                        }
                    ],
                },
                "num_hidden_layers": dflash_arch.num_hidden_layers,
                "num_key_value_heads": dflash_arch.num_key_value_heads,
                "head_size": dflash_arch.head_dim,
                "block_size": dflash_arch.block_size,
                "num_draft_tokens": dflash_arch.num_draft_tokens,
                "selector_top_k": dflash_arch.selector_top_k,
                "mask_token_id": dflash_arch.mask_token_id,
                "sliding_window": dflash_arch.sliding_window,
                "main_aux_hidden_states": "aux_hidden_states",
                "inputs": {
                    "aux_hidden_states": "aux_hidden_states",
                    "input_ids": "input_ids",
                    "qkv_row_map": "qkv_row_map",
                    "block_row_index": "block_row_index",
                    "cumulative_sequence_lengths": "cumulative_sequence_lengths",
                    "past_sequence_lengths": "past_sequence_lengths",
                    "block_table": "block_table",
                    "attention_metadata": "attention_metadata",
                    "past_key_names": "past_key_values.%d.key",
                    "past_value_names": "past_key_values.%d.value",
                },
                "outputs": {
                    "candidate_ids": "draft_candidate_ids",
                    "scores": "draft_scores",
                    "present_key_names": "present.%d.key",
                    "present_value_names": "present.%d.value",
                },
            },
        },
        "engine": engine_cfg,
        "search": {
            "do_sample": False,
            "top_k": 1,
            "temperature": 1.0,
            "num_beams": 1,
            "num_return_sequences": 1,
            "max_length": DEFAULT_MAX_CONTEXT_LENGTH,
            "min_length": 0,
            "past_present_share_buffer": False,
        },
        "runtime_profiles": default_runtime_profiles(
            "model.onnx",
            x_int4=arch.num_hidden_layers,
            y_int3=0,
            z_int2=0,
            num_experts=arch.num_experts,
            hidden_size=arch.hidden_size,
            inter_size=arch.moe_intermediate_size,
            reserved_blocks=reserved_blocks,
            reserved_blocks_by_batch={
                b: compute_dflash2_reserved_blocks(arch, dflash_arch, max_batch=b) for b in (1, 2, 4, 8)
            },
        ),
    }


# ---------------------------------------------------------------------------
# QMoE Layer Rewriting, Bank Quantization & Context-Tier Graphs
# ---------------------------------------------------------------------------


def _infer_qmoe_geometry(model: onnx.ModelProto) -> tuple[int, int, int]:
    """Infer `(num_experts, hidden_size, inter_size)` from the first QMoE node's initializers."""
    inits = {t.name: t for t in model.graph.initializer}
    for n in qmoe_nodes(model):
        w1 = inits.get(n.input[2]) if len(n.input) > 2 else None
        s1 = inits.get(n.input[3]) if len(n.input) > 3 else None
        s2 = inits.get(n.input[6]) if len(n.input) > 6 else None
        if w1 is not None and s1 is not None and s2 is not None and len(s1.dims) == 3 and len(s2.dims) == 3:
            num_experts = int(s1.dims[0])
            fc1_n = int(s1.dims[1])
            hidden_size = int(s2.dims[1])
            return num_experts, hidden_size, fc1_n // 2
    return 512, 2560, 640


QMOE_BANK_METADATA_NAME = "qmoe_bank_metadata.json"


def _load_qmoe_bank_metadata(pool_dir: Path) -> dict[str, dict]:
    p = pool_dir / QMOE_BANK_METADATA_NAME
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        banks = data.get("banks", {})
        return banks if isinstance(banks, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _save_qmoe_bank_metadata(pool_dir: Path, updates: dict[str, dict]) -> None:
    banks = _load_qmoe_bank_metadata(pool_dir)
    banks.update(updates)
    p = pool_dir / QMOE_BANK_METADATA_NAME
    tmp_p = pool_dir / f".{QMOE_BANK_METADATA_NAME}.tmp.{os.getpid()}"
    tmp_p.write_text(json.dumps({"banks": banks}, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_p, p)


def _int4_bank_meta_entry(
    *,
    num_layers: int,
    num_experts: int,
    hidden_size: int,
    inter_size: int,
    bs4: int,
    exp_w_sz: int,
    exp_s_sz: int,
    ckpt_fp: str | None = None,
) -> dict:
    entry = {
        "scales_file": "qmoe_scales.data",
        "weights_bytes": exp_w_sz,
        "scales_bytes": exp_s_sz,
        "num_layers": num_layers,
        "num_experts": num_experts,
        "hidden_size": hidden_size,
        "inter_size": inter_size,
        "bits": 4,
        "block_size": bs4,
        "mode": "symmetric_sm80",
        "sm80_prepack": True,
    }
    if ckpt_fp is not None:
        entry["checkpoint_fingerprint"] = ckpt_fp
    return entry


def _lowbit_bank_meta_entry(
    spec: tuple[str, int, int, str, bool, str, str, list[int], list[int]],
    *,
    num_layers: int,
    ckpt_fp: str | None = None,
) -> dict:
    proj, bits, bs, mode, sm80, _w_fn, s_fn, w_sh, s_sh = spec
    entry = {
        "proj": proj,
        "scales_file": s_fn,
        "weights_bytes": num_layers * int(np.prod(w_sh)),
        "scales_bytes": num_layers * int(np.prod(s_sh)) * 2,
        "num_layers": num_layers,
        "bits": bits,
        "block_size": bs,
        "mode": mode,
        "sm80_prepack": sm80,
        "w_shape": list(w_sh),
        "s_shape": list(s_sh),
    }
    if ckpt_fp is not None:
        entry["checkpoint_fingerprint"] = ckpt_fp
    return entry


def _int4_bank_sizes(num_layers: int, num_experts: int, hidden_size: int, inter_size: int, bs4: int) -> tuple[int, int]:
    """Return the expected `(qmoe_int4.data, qmoe_scales.data)` byte sizes."""
    fc1_w = num_experts * hidden_size * (2 * inter_size // 2)
    fc2_w = num_experts * inter_size * (hidden_size // 2)
    fc1_s = num_experts * (2 * inter_size) * (hidden_size // bs4) * 2
    fc2_s = num_experts * hidden_size * (inter_size // bs4) * 2
    return num_layers * (fc1_w + fc2_w), num_layers * (fc1_s + fc2_s)


def _lowbit_bank_specs(
    *, int3: bool, int2: bool, bs3: int, bs2: int, num_experts: int, hidden_size: int, inter_size: int
) -> list[tuple[str, int, int, str, bool, str, str, list[int], list[int]]]:
    """Return the INT3 / INT2 QMoE bank specs (`ensure_qmoe_banks` layout) needed by the requested recipe."""
    fc1_n, fc1_k = 2 * inter_size, hidden_size
    fc2_n, fc2_k = hidden_size, inter_size
    specs: list[tuple[str, int, int, str, bool, str, str, list[int], list[int]]] = []
    if int3:
        specs.extend(
            [
                (
                    "fc1",
                    3,
                    bs3,
                    "mse",
                    False,
                    f"qmoe_fc1_int3_b{bs3}.data",
                    f"qmoe_fc1_int3_b{bs3}_scales.data",
                    [num_experts, fc1_n, fc1_k * 3 // 8],
                    [num_experts, fc1_n, fc1_k // bs3],
                ),
                (
                    "fc2",
                    3,
                    bs3,
                    "mse",
                    False,
                    f"qmoe_fc2_int3_b{bs3}.data",
                    f"qmoe_fc2_int3_b{bs3}_scales.data",
                    [num_experts, fc2_n, fc2_k * 3 // 8],
                    [num_experts, fc2_n, fc2_k // bs3],
                ),
            ]
        )
    if int2:
        specs.extend(
            [
                (
                    "fc1",
                    2,
                    bs2,
                    "mse",
                    True,
                    f"qmoe_fc1_int2_b{bs2}_sm80.data",
                    f"qmoe_fc1_int2_b{bs2}_scales.data",
                    [num_experts, fc1_k, fc1_n // 4],
                    [num_experts, fc1_n, fc1_k // bs2],
                ),
                (
                    "fc2",
                    2,
                    bs2,
                    "mse",
                    True,
                    f"qmoe_fc2_int2_b{bs2}_sm80.data",
                    f"qmoe_fc2_int2_b{bs2}_scales.data",
                    [num_experts, fc2_k, fc2_n // 4],
                    [num_experts, fc2_n, fc2_k // bs2],
                ),
            ]
        )
    return specs


def _is_valid_qmoe_bank_pair(
    cand_dir: Path,
    w_fn: str,
    s_fn: str,
    exp_w_sz: int,
    exp_s_sz: int,
    *,
    req_meta: dict,
    req_ckpt_fp: str | None = None,
    require_fp: bool = False,
) -> bool:
    w_p = cand_dir / w_fn
    s_p = cand_dir / s_fn
    if not (w_p.is_file() and s_p.is_file()):
        return False
    if w_p.stat().st_size != exp_w_sz or s_p.stat().st_size != exp_s_sz:
        return False

    # A bank without its own provenance inherits the fingerprint its package records.
    bank_meta_p = cand_dir / "bank_metadata.json"
    recorded_pkg_fp = None
    if bank_meta_p.is_file():
        try:
            recorded_pkg_fp = json.loads(bank_meta_p.read_text(encoding="utf-8")).get("checkpoint_fingerprint")
        except (OSError, ValueError, TypeError, AttributeError):
            recorded_pkg_fp = None

    qmoe_banks = _load_qmoe_bank_metadata(cand_dir)
    entry = qmoe_banks.get(w_fn)
    if entry is not None:
        for k, v in req_meta.items():
            if k == "checkpoint_fingerprint":
                continue
            if entry.get(k) != v:
                return False
        recorded_fp = entry.get("checkpoint_fingerprint") or recorded_pkg_fp
    else:
        recorded_fp = recorded_pkg_fp
    if req_ckpt_fp is not None:
        if recorded_fp is not None and recorded_fp != req_ckpt_fp:
            return False
        if require_fp and recorded_fp != req_ckpt_fp:
            return False
    return True


def ensure_qmoe_int4_bank(
    pool_dir: Path,
    hf_dir: Path | None = None,
    num_layers: int = 48,
    num_experts: int = 512,
    hidden_size: int = 2560,
    inter_size: int = 640,
    bs4: int = 32,
    ckpt_fp: str | None = None,
) -> None:
    """Verify that `qmoe_int4.data` and `qmoe_scales.data` exist in `pool_dir`, quantizing from `hf_dir` if missing.

    `ckpt_fp` is the target fingerprint the banks must match when it is known without `hf_dir` (offline reuse).
    """
    w_p = pool_dir / "qmoe_int4.data"
    s_p = pool_dir / "qmoe_scales.data"
    fc1_w_sz = num_experts * hidden_size * (2 * inter_size // 2)
    fc2_w_sz = num_experts * inter_size * (hidden_size // 2)
    fc1_s_sz = num_experts * (2 * inter_size) * (hidden_size // bs4) * 2
    fc2_s_sz = num_experts * hidden_size * (inter_size // bs4) * 2
    exp_w_sz = num_layers * (fc1_w_sz + fc2_w_sz)
    exp_s_sz = num_layers * (fc1_s_sz + fc2_s_sz)
    req_ckpt_fp = ckpt_fp if ckpt_fp is not None else checkpoint_fingerprint(hf_dir)
    req_meta = _int4_bank_meta_entry(
        num_layers=num_layers,
        num_experts=num_experts,
        hidden_size=hidden_size,
        inter_size=inter_size,
        bs4=bs4,
        exp_w_sz=exp_w_sz,
        exp_s_sz=exp_s_sz,
        ckpt_fp=req_ckpt_fp,
    )
    if _is_valid_qmoe_bank_pair(
        pool_dir,
        "qmoe_int4.data",
        "qmoe_scales.data",
        exp_w_sz,
        exp_s_sz,
        req_meta=req_meta,
        req_ckpt_fp=req_ckpt_fp,
        require_fp=(req_ckpt_fp is not None),
    ):
        return
    if hf_dir is None or not hf_dir.exists():
        raise FileNotFoundError(
            f"Missing qmoe_int4.data / qmoe_scales.data in {pool_dir}. Pass --hf-dir to quantize them from the checkpoint."
        )

    pool_dir.mkdir(parents=True, exist_ok=True)
    hf_reader = HFCheckpointReader(hf_dir, require_checkpoint=True)
    if req_ckpt_fp is None:
        req_ckpt_fp = hf_reader.checkpoint_fingerprint()
        req_meta["checkpoint_fingerprint"] = req_ckpt_fp
    n_gpus = max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 0
    wave_size = min(8, max(1, n_gpus)) if n_gpus > 0 else 1

    tmp_w = pool_dir / f".qmoe_int4.data.tmp.{os.getpid()}"
    tmp_s = pool_dir / f".qmoe_scales.data.tmp.{os.getpid()}"
    try:
        with open(tmp_w, "wb") as fw, open(tmp_s, "wb") as fs:
            for start in range(0, num_layers, wave_size):
                layers = list(range(start, min(num_layers, start + wave_size)))

                def _quant_int4_layer(l_idx: int) -> tuple[bytes, bytes, bytes, bytes]:
                    dev = torch.device(f"cuda:{l_idx % n_gpus}") if n_gpus > 0 else torch.device("cpu")
                    pfx = f"model.layers.{l_idx}.mlp"
                    raw_gu = hf_reader.read_bf16_tensor(f"{pfx}.experts.gate_up_proj", device="cpu").to(dev)
                    half = raw_gu.shape[1] // 2
                    gu_dev = (
                        torch.stack([raw_gu[:, :half, :], raw_gu[:, half:, :]], dim=2).reshape_as(raw_gu).contiguous()
                    )
                    del raw_gu
                    dn_dev = hf_reader.read_bf16_tensor(f"{pfx}.experts.down_proj", device="cpu").to(dev).contiguous()
                    w1, s1 = fast_quant_prepack_batch(gu_dev, bits=4, block_size=bs4, is_qmoe=True, device=dev)
                    w2, s2 = fast_quant_prepack_batch(dn_dev, bits=4, block_size=bs4, is_qmoe=True, device=dev)
                    return (
                        w1.view(torch.uint8).numpy().tobytes(),
                        w2.view(torch.uint8).numpy().tobytes(),
                        s1.view(torch.uint16).numpy().tobytes(),
                        s2.view(torch.uint16).numpy().tobytes(),
                    )

                with ThreadPoolExecutor(max_workers=len(layers)) as ex:
                    wave_res = list(ex.map(_quant_int4_layer, layers))
                for w1b, w2b, s1b, s2b in wave_res:
                    fw.write(w1b)
                    fw.write(w2b)
                    fs.write(s1b)
                    fs.write(s2b)
        if tmp_w.stat().st_size != exp_w_sz or tmp_s.stat().st_size != exp_s_sz:
            raise ValueError(
                f"Quantized INT4 bank size mismatch: got ({tmp_w.stat().st_size}, {tmp_s.stat().st_size}), "
                f"expected ({exp_w_sz}, {exp_s_sz})"
            )
        os.replace(tmp_w, w_p)
        os.replace(tmp_s, s_p)
        _save_qmoe_bank_metadata(pool_dir, {"qmoe_int4.data": req_meta})
    finally:
        for tp in (tmp_w, tmp_s):
            if tp.exists():
                tp.unlink()


def ensure_qmoe_banks(
    pool_dir: Path,
    needed_specs: list[tuple[str, int, int, str, bool, str, str, list[int], list[int]]],
    hf_dir: Path | None = None,
    num_layers: int = 48,
    ckpt_fp: str | None = None,
) -> None:
    """Verify that all required low-bit QMoE bank files exist in `pool_dir`, quantizing from `hf_dir` if missing."""
    req_ckpt_fp = ckpt_fp if ckpt_fp is not None else checkpoint_fingerprint(hf_dir)
    need_build = []
    for spec in needed_specs:
        _proj, _bits, _bs, _mode, _sm80, w_fn, s_fn, w_sh, s_sh = spec
        exp_w_sz = num_layers * int(np.prod(w_sh))
        exp_s_sz = num_layers * int(np.prod(s_sh)) * 2
        req_meta = _lowbit_bank_meta_entry(spec, num_layers=num_layers, ckpt_fp=req_ckpt_fp)
        if not _is_valid_qmoe_bank_pair(
            pool_dir,
            w_fn,
            s_fn,
            exp_w_sz,
            exp_s_sz,
            req_meta=req_meta,
            req_ckpt_fp=req_ckpt_fp,
            require_fp=(req_ckpt_fp is not None),
        ):
            need_build.append(spec)

    if not need_build:
        return
    if hf_dir is None or not hf_dir.exists():
        missing_names = sorted({spec[5] for spec in need_build} | {spec[6] for spec in need_build})
        raise FileNotFoundError(
            f"Missing QMoE bank files in {pool_dir}: {missing_names}. Pass --hf-dir to quantize them from the checkpoint."
        )

    pool_dir.mkdir(parents=True, exist_ok=True)
    hf_reader = HFCheckpointReader(hf_dir, require_checkpoint=True)
    if req_ckpt_fp is None:
        req_ckpt_fp = hf_reader.checkpoint_fingerprint()
    n_gpus = max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 0
    wave_size = min(8, max(1, n_gpus)) if n_gpus > 0 else 1

    tmp_paths: dict[str, Path] = {}
    try:
        for spec in need_build:
            _, _, _, _, _, w_fn, s_fn, _, _ = spec
            for fn in (w_fn, s_fn):
                if fn not in tmp_paths:
                    tmp_paths[fn] = pool_dir / f".{fn}.tmp.{os.getpid()}"
                    tmp_paths[fn].write_bytes(b"")

        for start in range(0, num_layers, wave_size):
            layers = list(range(start, min(num_layers, start + wave_size)))

            def _quantize_layer(l_idx: int) -> dict[tuple[str, str], tuple[bytes, bytes]]:
                dev = torch.device(f"cuda:{l_idx % n_gpus}") if n_gpus > 0 else torch.device("cpu")
                pfx = f"model.layers.{l_idx}.mlp"
                need_fc1 = any(s[0] == "fc1" for s in need_build)
                need_fc2 = any(s[0] == "fc2" for s in need_build)
                gu_dev = None
                dn_dev = None
                if need_fc1:
                    raw_gu = hf_reader.read_bf16_tensor(f"{pfx}.experts.gate_up_proj", device="cpu").to(dev)
                    half = raw_gu.shape[1] // 2
                    gu_dev = (
                        torch.stack([raw_gu[:, :half, :], raw_gu[:, half:, :]], dim=2).reshape_as(raw_gu).contiguous()
                    )
                    del raw_gu
                if need_fc2:
                    dn_dev = hf_reader.read_bf16_tensor(f"{pfx}.experts.down_proj", device="cpu").to(dev).contiguous()

                out_bytes: dict[tuple[str, str], tuple[bytes, bytes]] = {}
                for proj, bits, bs, mode, sm80, w_fn, s_fn, _, _ in need_build:
                    src_t = gu_dev if proj == "fc1" else dn_dev
                    pw, ps = quantize_and_pack_raw_qmoe(src_t, bits=bits, block_size=bs, mode=mode, sm80_prepack=sm80)
                    out_bytes[(w_fn, s_fn)] = (
                        pw.numpy().tobytes(),
                        ps.view(torch.uint16).numpy().tobytes(),
                    )
                return out_bytes

            with ThreadPoolExecutor(max_workers=len(layers)) as ex:
                wave_res = list(ex.map(_quantize_layer, layers))

            for l_res in wave_res:
                for (w_fn, s_fn), (wb, sb) in l_res.items():
                    for fn, data in ((w_fn, wb), (s_fn, sb)):
                        with open(tmp_paths[fn], "ab") as f:
                            f.write(data)

        meta_updates: dict[str, dict] = {}
        for spec in need_build:
            _proj, _bits, _bs, _mode, _sm80, w_fn, s_fn, w_sh, s_sh = spec
            exp_w_sz = num_layers * int(np.prod(w_sh))
            exp_s_sz = num_layers * int(np.prod(s_sh)) * 2
            tw = tmp_paths[w_fn]
            ts = tmp_paths[s_fn]
            if tw.stat().st_size != exp_w_sz or ts.stat().st_size != exp_s_sz:
                raise ValueError(
                    f"Quantized bank size mismatch for {w_fn}/{s_fn}: "
                    f"got ({tw.stat().st_size}, {ts.stat().st_size}), expected ({exp_w_sz}, {exp_s_sz})"
                )
            meta_updates[w_fn] = _lowbit_bank_meta_entry(spec, num_layers=num_layers, ckpt_fp=req_ckpt_fp)
        # Publish only after every bank of this request is complete and verified.
        for fn, tmp_path in tmp_paths.items():
            os.replace(tmp_path, pool_dir / fn)
        _save_qmoe_bank_metadata(pool_dir, meta_updates)
    finally:
        for tp in tmp_paths.values():
            if tp.exists():
                tp.unlink()


def rewrite_qmoe_layers(
    model: onnx.ModelProto,
    int4_layers: list[int],
    int3_layers: list[int],
    int2_layers: list[int],
    bs4: int = 32,
    bs3: int = 64,
    bs2: int = 64,
) -> tuple[dict[int, dict], set[str]]:
    """Rewrite `com.microsoft::QMoE` nodes and external initializers in `model` in place for `(X, Y, Z)`.

    Returns `(layer_recipe, needed_bank_filenames)`.
    """
    x_set = set(int4_layers)
    y_set = set(int3_layers)
    z_set = set(int2_layers)
    nodes = qmoe_nodes(model)
    num_layers = len(nodes)
    if len(x_set) + len(y_set) + len(z_set) != num_layers or (x_set | y_set | z_set) != set(range(num_layers)):
        raise ValueError(
            f"(int4, int3, int2) layers must partition 0..{num_layers - 1}; "
            f"got sizes ({len(x_set)}, {len(y_set)}, {len(z_set)})"
        )

    num_experts, hidden_size, inter_size = _infer_qmoe_geometry(model)
    fc1_n, fc1_k = 2 * inter_size, hidden_size
    fc2_n, fc2_k = hidden_size, inter_size

    layer_recipe: dict[int, dict] = {}
    needed_banks: set[str] = set()
    for l_idx in range(num_layers):
        if l_idx in x_set:
            if bs4 != 32:
                raise ValueError(f"INT4 QMoE layers require bs4=32, got {bs4}")
            layer_recipe[l_idx] = {
                "base_int4": True,
                "sm80_prepack": True,
                "bits": 4,
                "bs": bs4,
                "fc1_w_file": "qmoe_int4.data",
                "fc1_s_file": "qmoe_scales.data",
                "fc2_w_file": "qmoe_int4.data",
                "fc2_s_file": "qmoe_scales.data",
            }
            needed_banks.update(("qmoe_int4.data", "qmoe_scales.data"))
        elif l_idx in y_set:
            w1 = f"qmoe_fc1_int3_b{bs3}.data"
            s1 = f"qmoe_fc1_int3_b{bs3}_scales.data"
            w2 = f"qmoe_fc2_int3_b{bs3}.data"
            s2 = f"qmoe_fc2_int3_b{bs3}_scales.data"
            layer_recipe[l_idx] = {
                "base_int4": False,
                "sm80_prepack": False,
                "bits": 3,
                "bs": bs3,
                "fc1_w_file": w1,
                "fc1_s_file": s1,
                "fc2_w_file": w2,
                "fc2_s_file": s2,
            }
            needed_banks.update((w1, s1, w2, s2))
        else:
            w1 = f"qmoe_fc1_int2_b{bs2}_sm80.data"
            s1 = f"qmoe_fc1_int2_b{bs2}_scales.data"
            w2 = f"qmoe_fc2_int2_b{bs2}_sm80.data"
            s2 = f"qmoe_fc2_int2_b{bs2}_scales.data"
            layer_recipe[l_idx] = {
                "base_int4": False,
                "sm80_prepack": True,
                "bits": 2,
                "bs": bs2,
                "fc1_w_file": w1,
                "fc1_s_file": s1,
                "fc2_w_file": w2,
                "fc2_s_file": s2,
            }
            needed_banks.update((w1, s1, w2, s2))

    g = model.graph
    inits_by_name = {t.name: t for t in g.initializer}
    new_nodes: list[onnx.NodeProto] = []
    qmoe_ordinal = 0
    for n in g.node:
        if n.domain == "com.microsoft" and n.op_type == "QMoE":
            l_idx = parse_layer_index(n.name)
            if l_idx is None and len(n.input) > 2:
                l_idx = parse_layer_index(n.input[2])
            if l_idx is None:
                l_idx = qmoe_ordinal
            qmoe_ordinal += 1
            cfg = layer_recipe[l_idx]
            b = cfg["bits"]
            bs = cfg["bs"]
            sm80_pre = bool(cfg["sm80_prepack"])
            pfx = f"model.layers.{l_idx}.mlp"
            w1_name = n.input[2] if len(n.input) > 2 and n.input[2] else f"{pfx}.fc1_experts_weights"
            s1_name = n.input[3] if len(n.input) > 3 and n.input[3] else f"{pfx}.fc1_scales"
            w2_name = n.input[5] if len(n.input) > 5 and n.input[5] else f"{pfx}.fc2_experts_weights"
            s2_name = n.input[6] if len(n.input) > 6 and n.input[6] else f"{pfx}.fc2_scales"
            node_inputs = [n.input[0], n.input[1], w1_name, s1_name, "", w2_name, s2_name]
            k_val = int(qmoe_attribute(n, "k", 10))

            if sm80_pre:
                fc1_w_dims = [num_experts, fc1_k, fc1_n // (8 // b)]
                fc2_w_dims = [num_experts, fc2_k, fc2_n // (8 // b)]
            else:
                fc1_w_dims = [num_experts, fc1_n, fc1_k * b // 8]
                fc2_w_dims = [num_experts, fc2_n, fc2_k * b // 8]
            fc1_s_dims = [num_experts, fc1_n, fc1_k // bs]
            fc2_s_dims = [num_experts, fc2_n, fc2_k // bs]

            fc1_w_sz = int(np.prod(fc1_w_dims))
            fc1_s_sz = int(np.prod(fc1_s_dims)) * 2
            fc2_w_sz = int(np.prod(fc2_w_dims))
            fc2_s_sz = int(np.prod(fc2_s_dims)) * 2

            if cfg["base_int4"]:
                w_layer_stride = fc1_w_sz + fc2_w_sz
                s_layer_stride = fc1_s_sz + fc2_s_sz
                inits_by_name[w1_name] = make_ext_init(
                    w1_name, "qmoe_int4.data", l_idx * w_layer_stride, fc1_w_sz, TensorProto.UINT8, fc1_w_dims
                )
                inits_by_name[w2_name] = make_ext_init(
                    w2_name,
                    "qmoe_int4.data",
                    l_idx * w_layer_stride + fc1_w_sz,
                    fc2_w_sz,
                    TensorProto.UINT8,
                    fc2_w_dims,
                )
                inits_by_name[s1_name] = make_ext_init(
                    s1_name, "qmoe_scales.data", l_idx * s_layer_stride, fc1_s_sz, TensorProto.BFLOAT16, fc1_s_dims
                )
                inits_by_name[s2_name] = make_ext_init(
                    s2_name,
                    "qmoe_scales.data",
                    l_idx * s_layer_stride + fc1_s_sz,
                    fc2_s_sz,
                    TensorProto.BFLOAT16,
                    fc2_s_dims,
                )
                new_nodes.append(
                    helper.make_node(
                        "QMoE",
                        node_inputs,
                        list(n.output),
                        name=n.name,
                        domain="com.microsoft",
                        activation_type="swiglu",
                        normalize_routing_weights=1,
                        k=k_val,
                        expert_weight_bits=4,
                        block_size=bs,
                        swiglu_fusion=1,
                        weights_prepacked=1,
                    )
                )
            else:
                inits_by_name[w1_name] = make_ext_init(
                    w1_name, cfg["fc1_w_file"], l_idx * fc1_w_sz, fc1_w_sz, TensorProto.UINT8, fc1_w_dims
                )
                inits_by_name[s1_name] = make_ext_init(
                    s1_name, cfg["fc1_s_file"], l_idx * fc1_s_sz, fc1_s_sz, TensorProto.BFLOAT16, fc1_s_dims
                )
                inits_by_name[w2_name] = make_ext_init(
                    w2_name, cfg["fc2_w_file"], l_idx * fc2_w_sz, fc2_w_sz, TensorProto.UINT8, fc2_w_dims
                )
                inits_by_name[s2_name] = make_ext_init(
                    s2_name, cfg["fc2_s_file"], l_idx * fc2_s_sz, fc2_s_sz, TensorProto.BFLOAT16, fc2_s_dims
                )
                new_nodes.append(
                    helper.make_node(
                        "QMoE",
                        node_inputs,
                        list(n.output),
                        name=n.name,
                        domain="com.microsoft",
                        activation_type="swiglu",
                        normalize_routing_weights=1,
                        k=k_val,
                        expert_weight_bits=b,
                        fc1_expert_weight_bits=b,
                        fc2_expert_weight_bits=b,
                        fc3_expert_weight_bits=b,
                        block_size=bs,
                        swiglu_fusion=1,
                        weights_prepacked=1 if sm80_pre else 0,
                        quant_type="int",
                    )
                )
        else:
            new_nodes.append(n)

    del g.node[:]
    g.node.extend(new_nodes)
    used_inputs = {inp for n in g.node for inp in n.input if inp}
    kept_inits = [t for name, t in inits_by_name.items() if name in used_inputs]
    del g.initializer[:]
    g.initializer.extend(kept_inits)
    del g.value_info[:]
    return layer_recipe, needed_banks


def compute_package_referenced_size(pkg_dir: Path, target_filename: str = "model.onnx") -> dict:
    spans: set[tuple[str, int, int]] = set()
    by_file: dict[str, int] = {}
    onnx_files = [f for f in (target_filename, "dflash2.onnx", "embedding.onnx") if (pkg_dir / f).exists()]
    for mname in onnx_files:
        m = onnx.load(str(pkg_dir / mname), load_external_data=False)
        for t in m.graph.initializer:
            ext = {e.key: e.value for e in t.external_data}
            if "location" in ext:
                loc = ext["location"]
                off = int(ext.get("offset", 0))
                ln = int(ext.get("length", 0))
                if not ln and (pkg_dir / loc).exists():
                    ln = (pkg_dir / loc).stat().st_size - off
                key = (loc, off, ln)
                if key not in spans:
                    spans.add(key)
                    by_file[loc] = by_file.get(loc, 0) + ln
    ple_bytes = sum(p.stat().st_size for p in (pkg_dir / "ple").glob("*.data")) if (pkg_dir / "ple").exists() else 0
    onnx_bytes = sum((pkg_dir / f).stat().st_size for f in onnx_files)
    qmoe_w_bytes = sum(
        v
        for k, v in by_file.items()
        if k.startswith("qmoe_") and not k.endswith("_scales.data") and k != "qmoe_scales.data"
    )
    qmoe_s_bytes = sum(
        v
        for k, v in by_file.items()
        if k.startswith("qmoe_") and (k.endswith("_scales.data") or k == "qmoe_scales.data")
    )
    total_bytes = sum(by_file.values()) + ple_bytes + onnx_bytes
    return {
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / 2**20, 2),
        "total_gib": round(total_bytes / 2**30, 3),
        "total_gb": round(total_bytes / 1e9, 3),
        "qmoe_weights_gib": round(qmoe_w_bytes / 2**30, 3),
        "qmoe_scales_gib": round(qmoe_s_bytes / 2**30, 3),
        "qmoe_total_gib": round((qmoe_w_bytes + qmoe_s_bytes) / 2**30, 3),
        "by_file_mib": {k: round(v / 2**20, 2) for k, v in sorted(by_file.items())},
    }


def configure_rc5_genai_config(
    config: dict,
    *,
    has_int3_layers: bool,
    prefill_chunk: int | None = None,
    stop_token_ids: list[int] | None = None,
    include_runtime_profiles: bool = True,
    offload_entries: dict[str, str] | None = None,
    parallel_devices: str | None = None,
    max_context_length: int | None = DEFAULT_MAX_CONTEXT_LENGTH,
    x_int4: int = 48,
    y_int3: int = 0,
    z_int2: int = 0,
    bs4: int = 32,
    bs3: int = 64,
    bs2: int = 64,
    capacity: ContextCapacity | None = None,
    tactic_cache_dir: Path | None = None,
    popularity_file: str | None = EXPERT_PROFILE_NAME,
    arch: gb.TargetArchSpec | None = None,
    dflash_arch: gb.DFlashArchSpec | None = None,
    clean_package: bool = False,
    kv_cache_dtype: str = "int8",
    offload_decoder_filename: str | None = None,
    runtime_profiles: list[dict] | None = None,
) -> list[str]:
    """Update `genai_config.json` in place for RC5 GPU + QMoE offload compatibility and return migration notes.

    `popularity_file` names the packaged expert popularity profile, or None when the package has none: the runtime
    profiles then do not request one.
    """
    model_sec = config.setdefault("model", {})
    # Before any qwen4_graph override below: otherwise a legacy qwen38_graph section would survive next to it.
    changes: list[str] = normalize_qwen4_graph_section(model_sec)
    dec_sec = model_sec.setdefault("decoder", {})
    if arch is not None:
        dec_sec["num_attention_heads"] = arch.num_attention_heads
        dec_sec["num_hidden_layers"] = arch.num_hidden_layers
        dec_sec["hidden_size"] = arch.hidden_size
        dec_sec["num_key_value_heads"] = arch.num_key_value_heads
        dec_sec["head_size"] = arch.head_dim
    else:
        dec_sec["num_attention_heads"] = 24
    if capacity is not None:
        model_sec["context_length"] = capacity.context_length
        model_sec.setdefault("qwen4_graph", {})["kv_capacity"] = capacity.kv_capacity
        model_sec["decoder"]["filename"] = capacity.graph_filename
    for token_key, token_val in PROTOCOL_BOUNDARY_TOKEN_IDS.items():
        if model_sec.get(token_key) != token_val:
            model_sec[token_key] = token_val

    if (
        capacity is None
        and max_context_length is not None
        and int(model_sec.get("context_length", 0)) < max_context_length
    ):
        model_sec["context_length"] = max_context_length

    qwen = model_sec.get("qwen4_graph")
    if isinstance(qwen, dict):
        changes.extend(migrate_qwen4_graph_config(qwen))
        if parallel_devices is not None:
            if parallel_devices:
                qwen["parallel_devices"] = parallel_devices
            else:
                qwen.pop("parallel_devices", None)
        prefill = qwen.setdefault("prefill", {})
        if prefill.get("enabled", True):
            chunk = RC5_PREFILL_CONFIG["chunk"] if prefill_chunk is None else prefill_chunk
            kv_cap = int(qwen.get("kv_capacity", 33032))
            if chunk <= 0 or chunk > kv_cap:
                raise ValueError(f"--prefill-chunk ({chunk}) must be in 1..{kv_cap}")
            prefill["chunk"] = chunk
            prefill["warmup_lengths"] = [w for w in RC5_PREFILL_CONFIG["warmup_lengths"] if w <= chunk]
        elif prefill_chunk is not None:
            if prefill_chunk <= 0 or prefill_chunk % 2 != 0:
                raise ValueError(
                    f"--prefill-chunk ({prefill_chunk}) must be a positive even integer when prefill.enabled is false"
                )
            prefill["chunk"] = prefill_chunk

    if stop_token_ids is not None:
        model_sec["eos_token_id"] = list(stop_token_ids)

    dec_opts = model_sec.setdefault("decoder", {}).setdefault("session_options", {})
    if capacity is not None:
        dec_opts["ep.cuda.gated_delta_net_bf16_precision"] = "bf16"
        if capacity.cache_layout == "fixed":
            dec_opts["graph_optimization_level"] = "ORT_DISABLE_ALL"
            dec_opts["ep.cuda.matmul_nbits_m_chunk_size"] = "512"
            dec_opts["ep.cuda.fpa_intb_profile_m"] = "1,2,4,8,16,32,64,128,256,512"
    prov_opts = dec_opts.get("provider_options")
    if isinstance(prov_opts, list):
        for entry in prov_opts:
            if isinstance(entry, dict) and isinstance(entry.get("cuda"), dict):
                cuda_opts = entry["cuda"]
                if "min_num_runs_before_cuda_graph_capture" in cuda_opts:
                    del cuda_opts["min_num_runs_before_cuda_graph_capture"]
                    changes.append(
                        "dropped decoder.session_options.provider_options.cuda.min_num_runs_before_cuda_graph_capture"
                    )
                cuda_opts.setdefault("enable_cuda_graph", "1")
                cuda_opts.setdefault("arena_extend_strategy", "kSameAsRequested")

    if has_int3_layers:
        dec_opts.update(INT3_DEQUANT_SESSION_OPTIONS)
    else:
        for k in INT3_DEQUANT_SESSION_OPTIONS:
            dec_opts.pop(k, None)

    if offload_entries:
        dec_opts.update(offload_entries)

    engine_sec = config.setdefault("engine", {})
    dyn_batch = engine_sec.setdefault("dynamic_batching", {})
    dyn_batch.setdefault("max_batch_size", DEFAULT_ENGINE_CONFIG["dynamic_batching"]["max_batch_size"])
    dyn_batch.setdefault("max_scheduled_tokens", DEFAULT_ENGINE_CONFIG["dynamic_batching"]["max_scheduled_tokens"])

    search_sec = config.setdefault("search", {})
    if capacity is not None:
        search_sec["max_length"] = capacity.context_length
        # Fixed graphs must not be resized by an automatic smaller-context profile.
        config["runtime_profiles"] = []
        if capacity.cache_layout == "fixed":
            engine_sec.pop("dynamic_batching", None)
        else:
            reserved_blocks = compute_dflash2_reserved_blocks(arch, dflash_arch)
            dyn_batch.update(
                block_size=256,
                max_batch_size=1,
                num_blocks=capacity.context_length // 256 + reserved_blocks,
                prefix_caching=True,
                dflash2_max_snapshots=1,
            )
            dyn_batch.pop("max_snapshots", None)
    elif max_context_length is not None and int(search_sec.get("max_length", 0)) < max_context_length:
        search_sec["max_length"] = max_context_length

    if include_runtime_profiles and capacity is None:
        if runtime_profiles is not None:
            config["runtime_profiles"] = json.loads(json.dumps(runtime_profiles))
        elif (
            arch is not None
            and arch.num_hidden_layers == 40
            and arch.hidden_size == 2048
            and DEFAULT_QWEN4_35B_RUNTIME_PROFILES_JSON.is_file()
        ):
            config["runtime_profiles"] = load_runtime_profiles_from_json(DEFAULT_QWEN4_35B_RUNTIME_PROFILES_JSON)
        else:
            dec_file = (
                None
                if offload_decoder_filename is not None
                else model_sec.get("decoder", {}).get("filename", "model.onnx")
            )
            eff_arch = arch or gb.DEFAULT_TARGET_ARCH
            n_lay = eff_arch.num_hidden_layers
            eff_y = y_int3 if (x_int4 != n_lay or y_int3 != 0 or z_int2 != 0) else (1 if has_int3_layers else 0)
            eff_x = (
                x_int4 if (x_int4 != n_lay or y_int3 != 0 or z_int2 != 0) else (n_lay - 1 if has_int3_layers else n_lay)
            )
            reserved_blocks = compute_dflash2_reserved_blocks(arch, dflash_arch)
            config["runtime_profiles"] = default_runtime_profiles(
                dec_file,
                x_int4=eff_x,
                y_int3=eff_y,
                z_int2=z_int2,
                bs4=bs4,
                bs3=bs3,
                bs2=bs2,
                popularity_file=popularity_file,
                num_experts=eff_arch.num_experts,
                hidden_size=eff_arch.hidden_size,
                inter_size=eff_arch.moe_intermediate_size,
                reserved_blocks=reserved_blocks,
                reserved_blocks_by_batch={
                    b: compute_dflash2_reserved_blocks(arch, dflash_arch, max_batch=b) for b in (1, 2, 4, 8)
                },
                kv_cache_dtype=kv_cache_dtype,
                offload_decoder_filename=offload_decoder_filename,
                clean_package=clean_package,
            )
    set_runtime_profiles_popularity_file(config.get("runtime_profiles"), popularity_file)
    if clean_package:
        apply_clean_package_config(config, tactic_cache_dir=tactic_cache_dir)
    elif tactic_cache_dir is not None:
        for section in ("decoder", "dflash2"):
            opts = model_sec.setdefault(section, {}).setdefault("session_options", {})
            opts["ep.cuda.gemm_tactic_cache_to_model"] = "0"
            opts["ep.cuda.gemm_tactic_cache_dir"] = str(tactic_cache_dir.resolve())
    return changes


def link_file(src: Path, dst: Path, copy: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if src.is_symlink():
        src = src.resolve()
    if not copy:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


DEFAULT_ORT_LIB_DIRS: tuple[Path, ...] = (
    Path("/home/tianlei/git/ort-qwen-gguf/build/cu130/Release"),
    Path("/home/tianlei/git/ort-gguf-bolt/build/cu130/Release"),
    Path("/home/tianlei/git/onnxruntime-qmoe-shared-direct/build/Linux/Release"),
)
DEFAULT_PLANE_LIB_CANDIDATES: tuple[Path, ...] = ()
# Where a non-clean package carries the standalone plane (--plane-lib), relative to the package.
PACKAGED_PLANE_LIBRARY = "provider/libqwen4_plane.so"


def _resolve_tokenizer_file(hf_dir: Path | None, filename: str, fallback_dir: Path | None = None) -> Path | None:
    """Resolve tokenizer assets, preferring `tokenizer-compat/` when `hf_dir` has no root `tokenizer.json` (Qwen4)."""
    if hf_dir is not None:
        compat_dir = hf_dir / "tokenizer-compat"
        use_compat = not (hf_dir / "tokenizer.json").is_file() and (compat_dir / "tokenizer.json").is_file()
        if use_compat and filename != "generation_config.json":
            if (compat_dir / filename).is_file():
                return compat_dir / filename
        if (hf_dir / filename).is_file():
            return hf_dir / filename
        if (compat_dir / filename).is_file():
            return compat_dir / filename
    if fallback_dir is not None and (fallback_dir / filename).is_file():
        return fallback_dir / filename
    return None


_GENAI_TARGET_ARCH_KEYS = (
    ("hidden_size", "hidden_size"),
    ("num_attention_heads", "num_attention_heads"),
    ("num_key_value_heads", "num_key_value_heads"),
    ("num_hidden_layers", "num_hidden_layers"),
    ("head_size", "head_dim"),
)
_GENAI_DFLASH_ARCH_KEYS = (
    ("num_hidden_layers", "num_hidden_layers"),
    ("num_key_value_heads", "num_key_value_heads"),
    ("head_size", "head_dim"),
    ("block_size", "block_size"),
    ("num_draft_tokens", "num_draft_tokens"),
    ("selector_top_k", "selector_top_k"),
    ("mask_token_id", "mask_token_id"),
    ("sliding_window", "sliding_window"),
)


def _genai_config_arch_fields(pkg_dir: Path) -> tuple[dict, dict]:
    """Return the target / drafter architecture fields recorded in `pkg_dir/genai_config.json`."""
    cfg_path = pkg_dir / "genai_config.json"
    if not cfg_path.is_file():
        return {}, {}
    model_sec = json.loads(cfg_path.read_text(encoding="utf-8")).get("model", {})
    dec, dfl = model_sec.get("decoder", {}), model_sec.get("dflash2", {})
    target = {field: int(dec[key]) for key, field in _GENAI_TARGET_ARCH_KEYS if key in dec}
    if "vocab_size" in model_sec:
        target["vocab_size"] = int(model_sec["vocab_size"])
    dflash = {field: int(dfl[key]) for key, field in _GENAI_DFLASH_ARCH_KEYS if key in dfl}
    return target, dflash


def _bank_arch_fields(
    bank_src: Path, tensor_locations: dict[str, dict], reference: gb.TargetArchSpec = gb.DEFAULT_TARGET_ARCH
) -> tuple[dict, dict]:
    """Return the target / drafter architecture fields recoverable from `genai_config.json` and the bank shapes.

    Head counts are recovered from projection widths with the head dimensions of `reference` unless recorded.
    """
    target, dflash = _genai_config_arch_fields(bank_src)
    lm_head = tensor_locations.get("lm_head.weight_t.qweight")
    if lm_head is not None and len(lm_head.get("dims", ())) == 3:
        target["vocab_size"] = int(lm_head["dims"][0])
        target["hidden_size"] = int(lm_head["dims"][1]) * 32
    layer_ids = {int(m.group(1)) for name in tensor_locations if (m := re.match(r"model\.layers\.(\d+)\.", name))}
    if layer_ids:
        target["num_hidden_layers"] = max(layer_ids) + 1
    for name, meta in tensor_locations.items():
        dims = meta.get("dims", ())
        if len(dims) != 3:
            continue
        if re.fullmatch(r"model\.layers\.\d+\.linear_attn\.out_proj\.weight_t\.qweight", name):
            target["linear_num_value_heads"] = int(dims[1]) * 32 // reference.linear_value_head_dim
        elif re.fullmatch(r"model\.layers\.\d+\.self_attn\.o_proj\.weight_t\.qweight", name):
            head_dim = target.get("head_dim", reference.head_dim)
            target["num_attention_heads"] = int(dims[1]) * 32 // head_dim
    base_kernel = tensor_locations.get("/dflash2/layers.0/attention_conv/prepare.base_kernel.0")
    if base_kernel is not None and len(base_kernel.get("dims", ())) >= 2:
        dflash["hidden_size"] = int(base_kernel["dims"][-2]) * int(base_kernel["dims"][-1])
        dflash["conv_group_size"] = int(base_kernel["dims"][-1])
    df_layer_ids = {
        int(m.group(1)) for name in tensor_locations if (m := re.match(r"/?dflash2[./]layers\.(\d+)[./]", name))
    }
    if df_layer_ids:
        dflash["num_hidden_layers"] = max(df_layer_ids) + 1
    return target, dflash


def _legacy_bank_arch_mismatches(bank_src: Path, tensor_locations: dict[str, dict]) -> list[str]:
    """List the ways banks without a recorded architecture differ from the Qwen3.8 defaults."""
    target, dflash = _bank_arch_fields(bank_src, tensor_locations)
    return [
        f"{kind} {field}={val} (Qwen3.8: {getattr(default, field)})"
        for kind, fields, default in (
            ("target", target, gb.DEFAULT_TARGET_ARCH),
            ("drafter", dflash, gb.DEFAULT_DFLASH_ARCH),
        )
        for field, val in sorted(fields.items())
        if val != getattr(default, field)
    ]


_DRAFTER_RUNTIME_FIELDS = frozenset(
    {"block_size", "num_draft_tokens", "selector_top_k", "mask_token_id", "sliding_window"}
)


def _legacy_bank_dimension_mismatches(
    bank_src: Path,
    tensor_locations: dict[str, dict],
    arch: gb.TargetArchSpec,
    dflash_arch: gb.DFlashArchSpec,
    *,
    check_target: bool,
    check_drafter: bool,
) -> list[str]:
    """List the bank dimensions recoverable from banks without a recorded architecture that differ from `arch` /
    `dflash_arch` (drafter runtime settings recorded in `genai_config.json` are not bank dimensions)."""
    target, dflash = _bank_arch_fields(bank_src, tensor_locations, reference=arch)
    checks = []
    if check_target:
        checks.append(("target", target, arch, "--hf-dir"))
    if check_drafter:
        dims = {k: v for k, v in dflash.items() if k not in _DRAFTER_RUNTIME_FIELDS}
        checks.append(("drafter", dims, dflash_arch, "--dflash-dir"))
    return [
        f"its {kind} {field}={val} differs from {flag} ({getattr(spec, field)})"
        for kind, fields, spec, flag in checks
        for field, val in sorted(fields.items())
        if val != getattr(spec, field)
    ]


def _recorded_checkpoint_fingerprint(bank_src: Path, key: str) -> str | None:
    meta_json = bank_src / "bank_metadata.json"
    if not meta_json.is_file():
        return None
    return json.loads(meta_json.read_text(encoding="utf-8")).get(key)


_SAFETENSORS_DTYPE_BITS = {
    "BOOL": 8,
    "F4": 4,
    "F6_E2M3": 6,
    "F6_E3M2": 6,
    "U8": 8,
    "I8": 8,
    "F8_E4M3": 8,
    "F8_E5M2": 8,
    "F8_E8M0": 8,
    "U16": 16,
    "I16": 16,
    "F16": 16,
    "BF16": 16,
    "U32": 32,
    "I32": 32,
    "F32": 32,
    "U64": 64,
    "I64": 64,
    "F64": 64,
}


def _check_safetensors_entry(shard: str, name: str, info: dict, base_off: int, size: int) -> None:
    """Check that the shard header entry's dtype, shape and byte range agree."""
    dtype, shape = info.get("dtype"), info.get("shape")
    if dtype not in _SAFETENSORS_DTYPE_BITS:
        raise ValueError(f"checkpoint shard {shard}: {name} has unsupported dtype {dtype!r}")
    if not isinstance(shape, list) or any(type(dim) is not int or dim < 0 for dim in shape):
        raise ValueError(f"checkpoint shard {shard}: {name} has invalid shape {shape!r}")
    start, end = info["data_offsets"]
    if type(start) is not int or type(end) is not int or not 0 <= start <= end or base_off + end > size:
        raise ValueError(f"checkpoint shard {shard} is truncated: {name} ends past its {size} bytes")
    expected = (math.prod(shape) * _SAFETENSORS_DTYPE_BITS[dtype] + 7) // 8
    if end - start != expected:
        raise ValueError(
            f"checkpoint shard {shard}: {name} spans {end - start} bytes, but {dtype} {shape} needs {expected}"
        )


def _requested_checkpoint_fingerprint(path: Path | None, flag: str) -> str | None:
    """Validate checkpoint structure and provenance without imposing a decoder on unused tensors."""
    if path is None:
        return None
    try:
        reader = HFCheckpointReader(path, require_checkpoint=True)
        if not reader.weight_map:
            raise ValueError("checkpoint has no weights")
        headers = {}
        for shard in sorted(set(reader.weight_map.values())):
            if not (path / shard).is_file():
                raise FileNotFoundError(f"missing checkpoint shard {shard}")
            size = (path / shard).stat().st_size
            base_off, header = reader._get_header(shard)
            for name, info in header.items():
                if name == "__metadata__":
                    continue
                _check_safetensors_entry(shard, name, info, base_off, size)
            headers[shard] = header
        missing = sorted(name for name, shard in reader.weight_map.items() if name not in headers[shard])
        if missing:
            raise ValueError(f"checkpoint index names tensors missing from their shards: {', '.join(missing[:5])}")
        return reader.checkpoint_fingerprint()
    except (OSError, ValueError, KeyError, TypeError, struct.error) as error:
        raise ValueError(f"Cannot verify checkpoint supplied with {flag}: {path}: {error}") from error


def _resolve_reused_bank_arch(
    bank_src: Path,
    tensor_locations: dict[str, dict],
    hf_dir: Path | None,
    dflash_dir: Path | None,
    linear_bits: int | None,
    dflash_fingerprint: str | None = None,
    target_fingerprint: str | None = None,
) -> tuple[gb.TargetArchSpec, gb.DFlashArchSpec] | None:
    """Return the `(target, drafter)` architectures of the banks in `bank_src`, or None when they must be rebuilt.

    The checkpoint configs take precedence when present; otherwise the architectures recorded in `bank_metadata.json`
    are used. Banks predating recorded architectures are accepted only when they demonstrably are Qwen3.8 banks, and
    their recoverable dimensions must match the checkpoint configs. The packed projection bit width is read from the
    bank tensor shapes (or the recorded `linear_bits`). `dflash_fingerprint`, the fingerprint of the `dflash_dir`
    checkpoint, must equal the drafter fingerprint recorded with the banks: architecture alone cannot tell drafter
    checkpoints with different weights apart.
    """
    hf_cfg = hf_dir is not None and (hf_dir / "config.json").is_file()
    df_cfg = dflash_dir is not None and (dflash_dir / "config.json").is_file()
    rec_arch, rec_dflash, rec_bits = gb.load_bank_arch_metadata(bank_src)
    bank_bits = gb.infer_projection_bits(tensor_locations) or rec_bits
    if bank_bits is None:
        raise ValueError(
            f"Cannot determine the projection bit width of the banks in --reuse-banks-from {bank_src}; "
            "rebuild them from --hf-dir / --dflash-dir"
        )
    req_bits = bank_bits if linear_bits is None else int(linear_bits)

    dflash_arch = gb.DFlashArchSpec.from_hf_dir(dflash_dir) if df_cfg else rec_dflash
    if hf_cfg:
        arch = gb.TargetArchSpec.from_hf_dir(hf_dir, dflash_dir, linear_bits=req_bits)
    else:
        arch = dataclasses.replace(rec_arch, linear_bits=req_bits) if rec_arch is not None else None
    if arch is None or dflash_arch is None:
        mismatches = _legacy_bank_arch_mismatches(bank_src, tensor_locations)
        if mismatches:
            raise ValueError(
                f"--reuse-banks-from {bank_src} records no target/drafter architecture and is not a Qwen3.8 bank "
                f"({'; '.join(mismatches)}). Pass --hf-dir and --dflash-dir with the original config.json files."
            )
        arch = arch or dataclasses.replace(gb.DEFAULT_TARGET_ARCH, linear_bits=req_bits)
        dflash_arch = dflash_arch or gb.DEFAULT_DFLASH_ARCH
    if not df_cfg:
        arch = dataclasses.replace(arch, dflash_tap_layers=dflash_arch.target_layer_ids)

    stale = []
    if target_fingerprint is not None:
        recorded_target_fp = _recorded_checkpoint_fingerprint(bank_src, "checkpoint_fingerprint")
        if recorded_target_fp is None:
            stale.append("it records no target checkpoint fingerprint to verify against --hf-dir")
        elif recorded_target_fp != target_fingerprint:
            stale.append("its target weights differ from --hf-dir (checkpoint fingerprint mismatch)")
    if bank_bits != req_bits:
        stale.append(f"its projection banks are {bank_bits}-bit but --linear-bits {req_bits} was requested")
    if rec_arch is not None and dataclasses.replace(rec_arch, linear_bits=req_bits) != arch:
        stale.append("its recorded target architecture differs from --hf-dir")
    if rec_dflash is not None and rec_dflash != dflash_arch:
        stale.append("its recorded drafter architecture differs from --dflash-dir")
    stale += _legacy_bank_dimension_mismatches(
        bank_src,
        tensor_locations,
        arch,
        dflash_arch,
        check_target=rec_arch is None and hf_cfg,
        check_drafter=rec_dflash is None and df_cfg,
    )
    if dflash_fingerprint is not None:
        recorded_dflash_fp = _recorded_checkpoint_fingerprint(bank_src, "dflash_checkpoint_fingerprint")
        if recorded_dflash_fp is None:
            stale.append("it records no drafter checkpoint fingerprint to verify against --dflash-dir")
        elif recorded_dflash_fp != dflash_fingerprint:
            stale.append("its drafter weights differ from --dflash-dir (checkpoint fingerprint mismatch)")
    if not stale:
        return arch, dflash_arch
    if hf_dir is not None and hf_dir.is_dir() and dflash_dir is not None and dflash_dir.is_dir():
        print(f"Rebuilding banks instead of reusing {bank_src}: {'; '.join(stale)}", flush=True)
        return None
    hint = f"Pass --linear-bits {bank_bits} to reuse them, or " if bank_bits != req_bits else "Pass "
    raise ValueError(
        f"Cannot reuse the banks in {bank_src}: {'; '.join(stale)}. {hint}--hf-dir / --dflash-dir to rebuild them."
    )


def _recover_base_pkg_arch(
    base_pkg: Path, model: onnx.ModelProto, hf_dir: Path | None, dflash_dir: Path | None
) -> tuple[gb.TargetArchSpec, gb.DFlashArchSpec]:
    """Recover the `(target, drafter)` architectures of a `--base-pkg` package.

    Prefers the architectures recorded in its `bank_metadata.json`, then the checkpoint configs, and finally the
    decoder / drafter fields of its `genai_config.json` and bank shapes combined with the QMoE geometry of its graph.
    """
    arch, dflash_arch, rec_bits = gb.load_bank_arch_metadata(base_pkg)
    if arch is None and hf_dir is not None and (hf_dir / "config.json").is_file():
        arch = gb.TargetArchSpec.from_hf_dir(hf_dir, dflash_dir, linear_bits=rec_bits or 8)
    if dflash_arch is None and dflash_dir is not None and (dflash_dir / "config.json").is_file():
        dflash_arch = gb.DFlashArchSpec.from_hf_dir(dflash_dir)
    if arch is None or dflash_arch is None:
        try:
            tensor_locations, _ = gb.load_bank_metadata_from_dir(base_pkg)
        except (OSError, ValueError, KeyError):
            tensor_locations = {}
        target_fields, dflash_fields = _bank_arch_fields(base_pkg, tensor_locations)
    if arch is None:
        num_experts, _hidden, inter_size = _infer_qmoe_geometry(model)
        fields = {"num_experts": num_experts, "moe_intermediate_size": inter_size, **target_fields}
        if rec_bits is not None:
            fields["linear_bits"] = rec_bits
        arch = dataclasses.replace(gb.DEFAULT_TARGET_ARCH, **fields)
    if dflash_arch is None:
        dflash_arch = dataclasses.replace(gb.DEFAULT_DFLASH_ARCH, **dflash_fields)
    return arch, dflash_arch


def _initialize_package_output(out_pkg: Path, *, provider: bool, ple: bool) -> None:
    out_pkg.mkdir()
    if provider:
        (out_pkg / "provider").mkdir()
    if ple:
        (out_pkg / "ple").mkdir()


def _stage_package_output(out_pkg: Path, cleanup: ExitStack) -> Path:
    if out_pkg.name in ("", ".."):
        raise ValueError("Package output must name a directory.")
    out_pkg.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(cleanup.enter_context(tempfile.TemporaryDirectory(prefix=".qwen4-build-", dir=out_pkg.parent)))
    return staging / out_pkg.name


def _publish_package_output(staged: Path, out_pkg: Path) -> None:
    if not (out_pkg.exists() or out_pkg.is_symlink()):
        _rename_path(staged, out_pkg)
        return
    # Keep the backup outside staging cleanup in case rollback itself fails.
    backup_dir = Path(tempfile.mkdtemp(prefix=".qwen4-previous-", dir=out_pkg.parent))
    backup = backup_dir / out_pkg.name
    try:
        _rename_path(out_pkg, backup)
    except OSError:
        backup_dir.rmdir()
        raise
    try:
        _rename_path(staged, out_pkg)
    except BaseException:
        try:
            _rename_path(backup, out_pkg)
        except OSError as error:
            raise RuntimeError(f"Could not restore {out_pkg}; the previous package is at {backup}") from error
        backup_dir.rmdir()
        raise
    shutil.rmtree(backup_dir)


def _link_package_root(out_pkg: Path, link_root: Path | None) -> None:
    if link_root is not None and link_root.resolve() != out_pkg.parent.resolve():
        link_root.mkdir(parents=True, exist_ok=True)
        link_path = link_root / out_pkg.name
        if link_path.is_symlink() or link_path.exists():
            if link_path.is_symlink():
                link_path.unlink()
        if not link_path.exists():
            link_path.symlink_to(out_pkg.resolve())


def _prepare_procedural_base_assets(
    out_pkg: Path,
    hf_dir: Path | None,
    dflash_dir: Path | None,
    *,
    reuse_banks_from: Path | None = None,
    kv_scale_file: Path | None = None,
    expert_profile: Path | None = None,
    copy: bool = False,
    rope_config: RopeConfig = DEFAULT_ROPE,
    capacity: ContextCapacity | None = None,
    linear_bits: int | None = None,
    clean_package: bool = False,
    ple_num_files: int = 1,
    qmoe_layer_count: int | None = None,
    before_build: Callable[[gb.TargetArchSpec], None] | None = None,
    tree_budget: int | None = None,
) -> tuple[onnx.ModelProto, Path | None, gb.TargetArchSpec, gb.DFlashArchSpec]:
    """Procedurally build or link non-QMoE `.data` / `ple/` banks and construct `embedding.onnx`, `dflash2.onnx`,
    and the initial target `model.onnx` `ModelProto` directly from `hf_dir` and `dflash_dir`.

    `linear_bits=None` keeps the projection bit width of reused banks (8 when the banks are built).
    When a checkpoint is omitted during reuse, its recorded fingerprint is carried forward.
    `qmoe_layer_count`, when given, must equal the resolved target layer count before writing output.
    `before_build`, when given, validates the resolved target architecture before writing output.
    `tree_budget`, when given, exports a target that verifies trees of that many drafts instead of chains.
    """
    req_ckpt_fp = _requested_checkpoint_fingerprint(hf_dir, "--hf-dir")
    req_dflash_fp = _requested_checkpoint_fingerprint(dflash_dir, "--dflash-dir")
    split_non_qmoe_files = (
        "norm_and_rope.data",
        "attn_consts.data",
        "contrib_weights.data",
        "matmul_int8.data",
        "matmul_scales.data",
    )
    common_non_qmoe_files = (
        "embedding.onnx.data",
        "ple_table.txt",
        "weights_pool.txt",
    )
    has_reusable_ple = reuse_banks_from is not None and (
        (reuse_banks_from / "ple").is_dir() or (reuse_banks_from / "ple_int8.data").is_file()
    )
    can_reuse = (
        reuse_banks_from is not None
        and reuse_banks_from.is_dir()
        and all((reuse_banks_from / fn).is_file() for fn in common_non_qmoe_files)
        and ((reuse_banks_from / "dflash2.onnx.data").is_file() or (reuse_banks_from / "model.onnx.data").is_file())
        and (
            all((reuse_banks_from / fn).is_file() for fn in split_non_qmoe_files)
            or (reuse_banks_from / "model.onnx.data").is_file()
        )
        and has_reusable_ple
    )
    arch: gb.TargetArchSpec | None = None
    dflash_arch: gb.DFlashArchSpec | None = None
    if can_reuse:
        bank_src = reuse_banks_from.resolve()
        tensor_locations, embedded_weights = gb.load_bank_metadata_from_dir(bank_src)
        reused = _resolve_reused_bank_arch(
            bank_src, tensor_locations, hf_dir, dflash_dir, linear_bits, req_dflash_fp, req_ckpt_fp
        )
        if reused is None:
            can_reuse = False
        else:
            arch, dflash_arch = reused
    if not can_reuse:
        if hf_dir is None or not hf_dir.is_dir():
            raise FileNotFoundError(f"Valid --hf-dir checkpoint directory is required, got {hf_dir}")
        if dflash_dir is None or not dflash_dir.is_dir():
            raise FileNotFoundError(f"Valid --dflash-dir checkpoint directory is required, got {dflash_dir}")
        arch = gb.TargetArchSpec.from_hf_dir(hf_dir, dflash_dir, linear_bits=linear_bits or 8)
        dflash_arch = gb.DFlashArchSpec.from_hf_dir(dflash_dir)
    # Fail before any bank is linked or built when the INT8 K/V cache has no calibrated scales.
    kv_scales = gb.load_calibrated_kv_scales(kv_scale_file, arch=arch)
    position_capacity = capacity if capacity is not None else ContextCapacity(DEFAULT_MAX_CONTEXT_LENGTH)
    target_rows = draft_rows = position_capacity.positional_rows
    positions = position_config(
        rope_config, target_rows, draft_rows, capacity, dflash_rope_theta=dflash_arch.rope_theta
    )

    if can_reuse:
        validate_reused_positions(bank_src, tensor_locations)
    if qmoe_layer_count is not None and qmoe_layer_count != arch.num_hidden_layers:
        raise ValueError(
            f"The QMoE recipe covers {qmoe_layer_count} layers but the target has {arch.num_hidden_layers}; "
            "pass --qmoe-xyz / -x -y -z values that sum to the target layer count"
        )
    if before_build is not None:
        before_build(arch)
    _initialize_package_output(out_pkg, provider=not clean_package, ple=ple_num_files != 1)

    if can_reuse:
        for fn in common_non_qmoe_files:
            if fn in ("weights_pool.txt", "ple_table.txt"):
                shutil.copy2(bank_src / fn, out_pkg / fn)
            else:
                link_file(bank_src / fn, out_pkg / fn, copy=copy)
        if (bank_src / "dflash2.onnx.data").is_file():
            link_file(bank_src / "dflash2.onnx.data", out_pkg / "dflash2.onnx.data", copy=copy)
        if all((bank_src / fn).is_file() for fn in split_non_qmoe_files):
            for fn in split_non_qmoe_files:
                link_file(bank_src / fn, out_pkg / fn, copy=copy)
        elif (bank_src / "model.onnx.data").is_file():
            writers = {fn: gb.BinaryBlobWriter(out_pkg / fn) for fn in split_non_qmoe_files}
            df_writer = (
                gb.BinaryBlobWriter(out_pkg / "dflash2.onnx.data")
                if not (bank_src / "dflash2.onnx.data").is_file()
                else None
            )
            try:
                with open(bank_src / "model.onnx.data", "rb") as f_cons:
                    for t_name, meta in list(tensor_locations.items()):
                        if meta.get("location") != "model.onnx.data":
                            continue
                        f_cons.seek(int(meta["offset"]))
                        raw = f_cons.read(int(meta["length"]))
                        if df_writer is not None and (t_name.startswith("dflash2.") or t_name.startswith("/dflash2/")):
                            tensor_locations[t_name] = df_writer.write_aligned(
                                raw, int(meta["dtype"]), list(meta["dims"])
                            )
                            continue
                        if ".qweight" in t_name:
                            dst_fn = "matmul_int8.data"
                        elif ".scales" in t_name:
                            dst_fn = "matmul_scales.data"
                        elif "rotary_emb" in t_name or "layernorm" in t_name or "norm" in t_name:
                            dst_fn = "norm_and_rope.data"
                        elif "indexer" in t_name or "linear_attn.alpha" in t_name or "linear_attn.beta" in t_name:
                            dst_fn = "attn_consts.data"
                        else:
                            dst_fn = "contrib_weights.data"
                        tensor_locations[t_name] = writers[dst_fn].write_aligned(
                            raw, int(meta["dtype"]), list(meta["dims"])
                        )
            finally:
                for w in writers.values():
                    w.close()
                if df_writer is not None:
                    df_writer.close()
        if not clean_package:
            for tsv_name in ("model.onnx.matmulnbits_fpa_intb.tsv", "dflash2.onnx.matmulnbits_fpa_intb.tsv"):
                tsv = bank_src / tsv_name
                if tsv.is_file():
                    shutil.copy2(tsv, out_pkg / tsv.name)
        if (bank_src / "ple_int8.data").is_file():
            link_file(bank_src / "ple_int8.data", out_pkg / "ple_int8.data", copy=copy)
        if (bank_src / "ple").is_dir():
            (out_pkg / "ple").mkdir(exist_ok=True)
            for p in sorted((bank_src / "ple").iterdir()):
                if p.is_file():
                    link_file(p, out_pkg / "ple" / p.name, copy=copy)
        for tok_fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
            if clean_package and is_clean_package_removable_file(tok_fn):
                continue
            src_tok = _resolve_tokenizer_file(hf_dir, tok_fn, fallback_dir=bank_src)
            if src_tok is not None and src_tok.is_file():
                link_file(src_tok, out_pkg / tok_fn, copy=copy)

        gb.build_reused_position_tables(
            out_pkg,
            tensor_locations,
            rope_config,
            target_rows,
            draft_rows,
            dflash_rope_theta=dflash_arch.rope_theta,
        )
        gb.write_weights_pool_txt(out_pkg, tensor_locations)
        gb.save_bank_metadata_to_dir(
            out_pkg,
            tensor_locations,
            embedded_weights,
            positions,
            checkpoint_fingerprint=req_ckpt_fp or _recorded_checkpoint_fingerprint(bank_src, "checkpoint_fingerprint"),
            target_arch=arch,
            dflash_arch=dflash_arch,
            dflash_checkpoint_fingerprint=req_dflash_fp
            or _recorded_checkpoint_fingerprint(bank_src, "dflash_checkpoint_fingerprint"),
        )

        emb_proto = gb.build_embedding_model_proto(vocab_size=arch.vocab_size, hidden_size=arch.hidden_size)
        onnx.save_model(emb_proto, str(out_pkg / "embedding.onnx"), save_as_external_data=False)

        n_groups = dflash_arch.num_conv_groups
        conv_g = dflash_arch.conv_group_size
        base_kernels_u16: dict[str, np.ndarray] = {}
        if dflash_dir is not None and (dflash_dir / "model.safetensors").is_file():
            df_loader = gb.CheckpointTensorLoader(dflash_dir)
            for lid in range(dflash_arch.num_hidden_layers):
                for kind in ("attention_conv", "mlp_conv"):
                    bk = df_loader.read_tensor(f"layers.{lid}.{kind}.base_kernel").to(torch.bfloat16).contiguous()
                    base_kernels_u16[f"/dflash2/layers.{lid}/{kind}/base_kernel_all_1x4x{n_groups}x{conv_g}"] = (
                        bk.reshape(1, 1, 4, n_groups, conv_g).view(torch.uint16).numpy().copy()
                    )
        else:
            with open(out_pkg / "dflash2.onnx.data", "rb") as f_df:
                for lid in range(dflash_arch.num_hidden_layers):
                    for kind in ("attention_conv", "mlp_conv"):
                        pfx = f"/dflash2/layers.{lid}/{kind}"
                        parts = []
                        for sfx in (
                            "prepare.base_kernel.0",
                            "prepare.base_kernel.1",
                            "finish.base_kernel.0",
                            "finish.base_kernel.1",
                        ):
                            meta = tensor_locations[f"{pfx}/{sfx}"]
                            f_df.seek(int(meta["offset"]))
                            raw = f_df.read(int(meta["length"]))
                            parts.append(np.frombuffer(raw, dtype=np.uint16).reshape(n_groups, conv_g).copy())
                        base_kernels_u16[f"{pfx}/base_kernel_all_1x4x{n_groups}x{conv_g}"] = np.stack(
                            parts, axis=0
                        ).reshape(1, 1, 4, n_groups, conv_g)
        dflash_proto = gb.build_dflash2_model_proto(
            tensor_locations,
            base_kernels_u16,
            block_size=dflash_arch.block_size,
            num_draft_tokens=dflash_arch.num_draft_tokens,
            selector_top_k=dflash_arch.selector_top_k,
            sliding_window=dflash_arch.sliding_window,
            dflash_arch=dflash_arch,
        )
        onnx.save_model(dflash_proto, str(out_pkg / "dflash2.onnx"), save_as_external_data=False)

        prof_path: Path | None = None
        if expert_profile is not None and expert_profile.is_file():
            prof_path = expert_profile.resolve()
            link_file(prof_path, out_pkg / EXPERT_PROFILE_NAME, copy=copy)
        elif (bank_src / EXPERT_PROFILE_NAME).is_file():
            link_file(bank_src / EXPERT_PROFILE_NAME, out_pkg / EXPERT_PROFILE_NAME, copy=copy)
            prof_path = out_pkg / EXPERT_PROFILE_NAME
        elif hf_dir is not None and hf_dir.is_dir():
            gb.build_expert_profile_from_hf(
                gb.CheckpointTensorLoader(hf_dir),
                out_pkg / EXPERT_PROFILE_NAME,
                list(KL_SINGLE_INT3_B64) if arch.is_qwen4_default else None,
                num_layers=arch.num_hidden_layers,
                num_experts=arch.num_experts,
            )
            prof_path = out_pkg / EXPERT_PROFILE_NAME
    else:
        hf_loader = gb.CheckpointTensorLoader(hf_dir)
        emb_locs = gb.build_embedding_from_hf(
            hf_loader, out_pkg, vocab_size=arch.vocab_size, hidden_size=arch.hidden_size
        )
        gb.build_ple_int8_from_hf(
            hf_loader, out_pkg, eos_token_id=arch.eos_token_id, arch=arch, num_files=ple_num_files
        )
        target_locs, embedded_weights = gb.build_target_non_qmoe_from_hf(
            hf_loader,
            out_pkg,
            fast_quant_prepack_batch,
            max_rotary_rows=target_rows,
            rope_config=rope_config,
            arch=arch,
        )
        tensor_locations = {**emb_locs, **target_locs}
        dflash_locs = gb.build_dflash2_from_hf(
            dflash_dir,
            out_pkg,
            tensor_locations,
            fast_quant_prepack_batch,
            max_position=draft_rows,
            dflash_arch=dflash_arch,
        )
        tensor_locations.update(dflash_locs)
        gb.write_weights_pool_txt(out_pkg, tensor_locations)
        gb.save_bank_metadata_to_dir(
            out_pkg,
            tensor_locations,
            embedded_weights,
            positions,
            checkpoint_fingerprint=req_ckpt_fp or hf_loader.checkpoint_fingerprint(),
            target_arch=arch,
            dflash_arch=dflash_arch,
            dflash_checkpoint_fingerprint=req_dflash_fp,
        )

        for tok_fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
            if clean_package and is_clean_package_removable_file(tok_fn):
                continue
            src_tok = _resolve_tokenizer_file(hf_dir, tok_fn)
            if src_tok is not None and src_tok.is_file():
                link_file(src_tok, out_pkg / tok_fn, copy=copy)

        if expert_profile is not None and expert_profile.is_file():
            link_file(expert_profile.resolve(), out_pkg / EXPERT_PROFILE_NAME, copy=copy)
        else:
            gb.build_expert_profile_from_hf(
                hf_loader,
                out_pkg / EXPERT_PROFILE_NAME,
                list(KL_SINGLE_INT3_B64) if arch.is_qwen4_default else None,
                num_layers=arch.num_hidden_layers,
                num_experts=arch.num_experts,
            )
        prof_path = out_pkg / EXPERT_PROFILE_NAME

    # Seed dummy QMoE INT4 locations so build_target_model_proto populates all QMoE nodes before rewrite_qmoe_layers
    n_exp = arch.num_experts
    h_dim = arch.hidden_size
    inter = arch.moe_intermediate_size
    fc1_w_sz = n_exp * h_dim * inter
    fc2_w_sz = n_exp * inter * (h_dim // 2)
    w_stride = fc1_w_sz + fc2_w_sz
    fc1_s_sz = n_exp * (2 * inter) * (h_dim // 32) * 2
    fc2_s_sz = n_exp * h_dim * (inter // 32) * 2
    s_stride = fc1_s_sz + fc2_s_sz
    for l_idx in range(arch.num_hidden_layers):
        pfx = f"model.layers.{l_idx}.mlp"
        tensor_locations.setdefault(
            f"{pfx}.fc1_experts_weights",
            {
                "location": "qmoe_int4.data",
                "offset": l_idx * w_stride,
                "length": fc1_w_sz,
                "dtype": TensorProto.UINT8,
                "dims": [n_exp, h_dim, inter],
            },
        )
        tensor_locations.setdefault(
            f"{pfx}.fc2_experts_weights",
            {
                "location": "qmoe_int4.data",
                "offset": l_idx * w_stride + fc1_w_sz,
                "length": fc2_w_sz,
                "dtype": TensorProto.UINT8,
                "dims": [n_exp, inter, h_dim // 2],
            },
        )
        tensor_locations.setdefault(
            f"{pfx}.fc1_scales",
            {
                "location": "qmoe_scales.data",
                "offset": l_idx * s_stride,
                "length": fc1_s_sz,
                "dtype": TensorProto.BFLOAT16,
                "dims": [n_exp, 2 * inter, h_dim // 32],
            },
        )
        tensor_locations.setdefault(
            f"{pfx}.fc2_scales",
            {
                "location": "qmoe_scales.data",
                "offset": l_idx * s_stride + fc1_s_sz,
                "length": fc2_s_sz,
                "dtype": TensorProto.BFLOAT16,
                "dims": [n_exp, h_dim, inter // 32],
            },
        )

    cache_args = {}
    if capacity is not None:
        cache_args.update(
            max_total_sequence_length=capacity.kv_capacity,
            indexer_state_capacity_attr=capacity.state_capacity,
        )
        if capacity.cache_layout == "fixed":
            cache_args.update(kv_capacity=capacity.kv_capacity, state_capacity=capacity.state_capacity)
    tree_args = {} if tree_budget is None else {"tree_verify": True, "verify_rows": tree_budget + 1}
    model = gb.build_target_model_proto(
        tensor_locations,
        embedded_weights,
        kv_scales=kv_scales,
        arch=arch,
        dflash_arch=dflash_arch,
        **cache_args,
        **tree_args,
    )
    metadata = {p.key: p.value for p in model.metadata_props}
    metadata["qwen4.position_config"] = json.dumps(positions, sort_keys=True)
    helper.set_model_props(model, metadata)
    return model, prof_path, arch, dflash_arch


def _build_rc5_package(
    out_pkg: Path,
    base_pkg: Path | None = None,
    *,
    _output_cleanup: ExitStack,
    x_int4: int,
    y_int3: int,
    z_int2: int,
    bs4: int = 32,
    bs3: int = 64,
    bs2: int = 64,
    kl_mode: str = "auto",
    study_json: Path | None = None,
    int4_layers: list[int] | None = None,
    int3_layers: list[int] | None = None,
    int2_layers: list[int] | None = None,
    pool_dir: Path | None = None,
    hf_dir: Path | None = None,
    dflash_dir: Path | None = None,
    reuse_banks_from: Path | None = None,
    kv_scale_file: Path | None = None,
    expert_profile: Path | None = None,
    provider_lib: Path | None = None,
    ort_lib_dir: Path | None = None,
    plane_lib: Path | None = None,
    context_tiers: tuple[str, ...] = (),
    prefill_chunk: int | None = None,
    stop_token_ids: list[int] | None = None,
    offload_mode: str | None = None,
    offload_placement: str = "adaptive",
    device_expert_bytes: str | None = None,
    host_expert_bytes: str | None = None,
    peer_device_ids: str | None = None,
    peer_device_expert_bytes: str | None = None,
    parallel_devices: str | None = None,
    target_resident_slots: int | None = None,
    total_resident_slots: int | None = None,
    min_slots_per_layer: int | None = None,
    uniform_profile_slots: bool = False,
    link_root: Path | None = None,
    copy: bool = False,
    extra_meta: dict | None = None,
    rope_config: RopeConfig = DEFAULT_ROPE,
    capacity: ContextCapacity | None = None,
    tactic_cache_dir: Path | None = None,
    linear_bits: int | None = None,
    clean_package: bool = False,
    _defer_clean_finalize: bool = False,
    ple_num_files: int = 1,
    runtime_profiles_json: Path | None = None,
    tree_budget: int | None = None,
    _staged_outputs: dict[Path, Path] | None = None,
    _reuse_source: Path | None = None,
) -> dict:
    """Build one self-contained Qwen3.8-Flash-Next RC5 `(x INT4 + y INT3 + z INT2)` package supporting GPU & QMoE offload.

    With `_staged_outputs`, the finished package is left in its staging directory (recorded as
    `_staged_outputs[out_pkg]`) for the caller to post-process and publish. `_reuse_source` names the published location
    of a staged `reuse_banks_from` package in the provenance.
    """
    t0 = time.time()
    if clean_package and any(p is not None for p in (provider_lib, ort_lib_dir, plane_lib)):
        raise ValueError(
            "--clean-package excludes bundled provider binaries; omit --provider-lib, --ort-lib-dir, and --plane-lib"
        )
    base_pkg_resolved = base_pkg.resolve() if base_pkg is not None else None
    reuse_resolved = reuse_banks_from.resolve() if reuse_banks_from is not None else None
    if rope_config != RopeConfig() and capacity is None:
        raise ValueError("An explicit max-context-length is required with a RoPE override")
    if base_pkg is not None and (capacity is not None or rope_config != RopeConfig()):
        raise ValueError("Use --reuse-banks-from, not --base-pkg, to construct configurable positional graphs")
    if capacity is not None and context_tiers:
        raise ValueError("Explicit capacity exports contain one target graph; omit --context-tiers")
    if rope_config.rope_type == "yarn":
        yarn_parameters(rope_config)
    if capacity is not None and tactic_cache_dir is None:
        tactic_cache_dir = out_pkg.parent / f"{out_pkg.name}-cache"
    if base_pkg is None and reuse_banks_from is None:
        hf_dir = hf_dir or DEFAULT_HF_DIR
        dflash_dir = dflash_dir or DEFAULT_DFLASH_DIR
    if tactic_cache_dir is not None:
        cache = tactic_cache_dir.resolve()
        for model_path in (out_pkg, base_pkg, reuse_banks_from, hf_dir, dflash_dir):
            if model_path is not None:
                root = model_path.resolve()
                if cache == root or cache.is_relative_to(root) or root.is_relative_to(cache):
                    raise ValueError(
                        "--tactic-cache-dir must be outside and separate from all model/checkpoint directories"
                    )
    reject_output_overlap(
        out_pkg,
        {
            "--base-pkg": base_pkg,
            "--reuse-banks-from": reuse_banks_from,
            "--pool-dir": pool_dir,
            "--hf-dir": hf_dir,
            "--dflash-dir": dflash_dir,
            "--kv-scale-file": kv_scale_file,
            "--expert-profile": expert_profile,
            "--provider-lib": provider_lib,
            "--ort-lib-dir": ort_lib_dir,
            "--plane-lib": plane_lib,
            "--kl-study-json": study_json,
            "--tactic-cache-dir": tactic_cache_dir,
        },
    )

    if base_pkg_resolved is not None:
        src_model_path = base_pkg_resolved / "model.onnx"
        if not src_model_path.is_file():
            raise FileNotFoundError(f"Missing target model.onnx in --base-pkg: {src_model_path}")
        if not (base_pkg_resolved / "genai_config.json").is_file():
            raise FileNotFoundError(
                f"Missing genai_config.json in --base-pkg: {base_pkg_resolved / 'genai_config.json'}"
            )
        model = onnx.load(str(src_model_path), load_external_data=False)
        props = {p.key: p.value for p in model.metadata_props}
        positions = json.loads(props.get("qwen4.position_config") or props.get("qwen38.position_config") or "{}")
        if positions.get("capacity") is not None:
            raise ValueError(
                "--base-pkg cannot convert an explicit-capacity package: legacy conversion resets graph capacity "
                "to 262K without reconciling the runtime configuration. Use --reuse-banks-from with "
                "--max-context-length and --cache-layout instead."
            )
        for n in model.graph.node:
            if n.op_type == "QMoEOffload":
                raise ValueError(
                    f"{src_model_path} contains legacy QMoEOffload nodes; rebuild with standard com.microsoft::QMoE nodes"
                )

    procedural_prof: Path | None = None
    if int4_layers is not None and int3_layers is not None and int2_layers is not None:
        requested_layers = len(int4_layers) + len(int3_layers) + len(int2_layers)
        needs_int4, needs_int3, needs_int2 = bool(int4_layers), bool(int3_layers), bool(int2_layers)
    else:
        requested_layers = x_int4 + y_int3 + z_int2
        needs_int4, needs_int3, needs_int2 = x_int4 > 0, y_int3 > 0, z_int2 > 0

    bank_search_dirs = [d for d in (base_pkg_resolved, reuse_resolved) if d is not None]
    default_pool_parent = (base_pkg_resolved or reuse_resolved or out_pkg.resolve()).parent
    effective_pool_dir = (pool_dir or (default_pool_parent / "_qmoe_lowbit_shared_banks")).resolve()
    req_ckpt_fp = (
        _requested_checkpoint_fingerprint(hf_dir, "--hf-dir")
        if base_pkg_resolved is not None
        else checkpoint_fingerprint(hf_dir)
    )
    if base_pkg_resolved is not None and req_ckpt_fp is not None:
        # Base conversion keeps the package's dense weights, so QMoE banks selected or quantized for --hf-dir must come
        # from the checkpoint the package was built from.
        base_ckpt_fp = _recorded_checkpoint_fingerprint(base_pkg_resolved, "checkpoint_fingerprint")
        if base_ckpt_fp is None:
            raise ValueError(
                f"--base-pkg {base_pkg_resolved} records no checkpoint fingerprint, so --hf-dir {hf_dir} cannot be "
                "verified against its weights; omit --hf-dir to reuse its banks, or rebuild from the checkpoint"
            )
        if base_ckpt_fp != req_ckpt_fp:
            raise ValueError(
                f"--hf-dir {hf_dir} is not the checkpoint --base-pkg {base_pkg_resolved} was built from "
                "(checkpoint fingerprint mismatch)"
            )
    if base_pkg_resolved is not None and dflash_dir is not None:
        # Base conversion keeps the package's drafter graph and weights, so a supplied --dflash-dir (used only to recover
        # a legacy drafter architecture) must match the checkpoint of that drafter.
        req_dflash_fp = _requested_checkpoint_fingerprint(dflash_dir, "--dflash-dir")
        recorded_dflash_fp = _recorded_checkpoint_fingerprint(base_pkg_resolved, "dflash_checkpoint_fingerprint")
        _, recorded_dflash_arch, _ = gb.load_bank_arch_metadata(base_pkg_resolved)
        if recorded_dflash_fp is None:
            raise ValueError(
                f"--base-pkg {base_pkg_resolved} records no drafter checkpoint fingerprint, so --dflash-dir {dflash_dir} "
                "cannot be verified against the drafter it keeps; omit --dflash-dir"
            )
        if recorded_dflash_fp != req_dflash_fp:
            raise ValueError(
                f"--dflash-dir {dflash_dir} is not the drafter of --base-pkg {base_pkg_resolved} (checkpoint fingerprint "
                "mismatch); base conversion keeps the package's drafter, so omit --dflash-dir"
            )
        if (
            recorded_dflash_arch is not None
            and (dflash_dir / "config.json").is_file()
            and gb.DFlashArchSpec.from_hf_dir(dflash_dir) != recorded_dflash_arch
        ):
            raise ValueError(
                f"--dflash-dir {dflash_dir} does not match the drafter architecture recorded by --base-pkg "
                f"{base_pkg_resolved}; base conversion keeps the package's drafter, so omit --dflash-dir"
            )
    if req_ckpt_fp is None and (base_pkg_resolved is not None or reuse_resolved is not None):
        # Offline base conversion and reuse keep the source package's target weights, so shared-pool banks must match
        # the fingerprint it records.
        req_ckpt_fp = _recorded_checkpoint_fingerprint(base_pkg_resolved or reuse_resolved, "checkpoint_fingerprint")
    # A source target without a recorded fingerprint cannot prove which checkpoint shared-pool banks came from.
    weights_src = base_pkg_resolved or reuse_resolved
    pool_unverifiable = req_ckpt_fp is None and weights_src is not None
    pool_candidates = [] if pool_unverifiable else [effective_pool_dir]
    unverifiable_pool_hint = (
        f"{'--base-pkg' if base_pkg_resolved is not None else '--reuse-banks-from'} {weights_src} records no target "
        f"checkpoint fingerprint, so banks in the shared pool {effective_pool_dir} cannot be verified against its "
        "weights. "
        + (
            "Use a base package built with a recorded checkpoint, or pick a recipe its own banks cover."
            if base_pkg_resolved is not None
            else "Pass --hf-dir to quantize them from the checkpoint."
        )
    )

    def _require_offline_banks(num_layers: int, num_experts: int, hidden_size: int, inter_size: int) -> None:
        # Nothing can quantize replacements in offline mode, so check every eligible source before resetting output.
        if hf_dir is not None:
            return
        candidates = [*bank_search_dirs, *pool_candidates]
        hint = (
            unverifiable_pool_hint
            if pool_unverifiable
            else f"No compatible banks in {candidates}. Pass --hf-dir to quantize them from the checkpoint."
        )

        def has_bank(w: str, s: str, w_sz: int, s_sz: int, meta: dict) -> bool:
            return any(
                _is_valid_qmoe_bank_pair(
                    d,
                    w,
                    s,
                    w_sz,
                    s_sz,
                    req_meta=meta,
                    req_ckpt_fp=req_ckpt_fp,
                    require_fp=req_ckpt_fp is not None,
                )
                for d in candidates
            )

        if needs_int4:
            w_sz, s_sz = _int4_bank_sizes(num_layers, num_experts, hidden_size, inter_size, bs4)
            meta = _int4_bank_meta_entry(
                num_layers=num_layers,
                num_experts=num_experts,
                hidden_size=hidden_size,
                inter_size=inter_size,
                bs4=bs4,
                exp_w_sz=w_sz,
                exp_s_sz=s_sz,
                ckpt_fp=req_ckpt_fp,
            )
            if not has_bank("qmoe_int4.data", "qmoe_scales.data", w_sz, s_sz, meta):
                raise FileNotFoundError(f"Missing qmoe_int4.data / qmoe_scales.data: {hint}")
        specs = _lowbit_bank_specs(
            int3=needs_int3,
            int2=needs_int2,
            bs3=bs3,
            bs2=bs2,
            num_experts=num_experts,
            hidden_size=hidden_size,
            inter_size=inter_size,
        )
        missing = [
            spec
            for spec in specs
            if not has_bank(
                spec[5],
                spec[6],
                num_layers * int(np.prod(spec[7])),
                num_layers * int(np.prod(spec[8])) * 2,
                _lowbit_bank_meta_entry(spec, num_layers=num_layers, ckpt_fp=req_ckpt_fp),
            )
        ]
        if missing:
            missing_names = sorted({spec[5] for spec in missing} | {spec[6] for spec in missing})
            raise FileNotFoundError(f"Missing QMoE bank files {missing_names}: {hint}")

    destination = out_pkg
    if base_pkg_resolved is not None:
        arch, dflash_arch = _recover_base_pkg_arch(base_pkg_resolved, model, hf_dir, dflash_dir)
        if requested_layers != len(qmoe_nodes(model)):
            raise ValueError(
                f"The QMoE recipe covers {requested_layers} layers but --base-pkg has {len(qmoe_nodes(model))} "
                "QMoE layers; pass --qmoe-xyz / -x -y -z values that sum to the target layer count"
            )
        ensure_rc5_speculative_prefix_commit(model)
        fused_routers = fuse_router_gate_up_proj(model)
        ensure_unified_dynamic_cache_model(model, 262152, 8259)
        _require_offline_banks(len(qmoe_nodes(model)), *_infer_qmoe_geometry(model))
        out_pkg = _stage_package_output(destination, _output_cleanup)
        _initialize_package_output(out_pkg, provider=not clean_package, ple=(base_pkg_resolved / "ple").exists())
    else:
        out_pkg = _stage_package_output(destination, _output_cleanup)
        model, procedural_prof, arch, dflash_arch = _prepare_procedural_base_assets(
            out_pkg,
            hf_dir,
            dflash_dir,
            reuse_banks_from=reuse_resolved,
            kv_scale_file=kv_scale_file,
            expert_profile=expert_profile,
            copy=copy,
            rope_config=rope_config,
            capacity=capacity,
            linear_bits=linear_bits,
            clean_package=clean_package,
            ple_num_files=ple_num_files,
            qmoe_layer_count=requested_layers,
            tree_budget=tree_budget,
            before_build=lambda target: _require_offline_banks(
                target.num_hidden_layers, target.num_experts, target.hidden_size, target.moe_intermediate_size
            ),
        )
        fused_routers = arch.num_hidden_layers

    nodes = qmoe_nodes(model)
    num_layers = len(nodes)
    if num_layers == 0:
        raise ValueError("Target model has no com.microsoft::QMoE nodes")

    if int4_layers is not None and int3_layers is not None and int2_layers is not None:
        layers_4, layers_3, layers_2 = sorted(int4_layers), sorted(int3_layers), sorted(int2_layers)
        resolved_kl_mode = kl_mode
    else:
        layers_4, layers_3, layers_2, resolved_kl_mode = select_qmoe_layers_by_kl(
            x_int4,
            y_int3,
            z_int2,
            kl_mode=kl_mode,
            bs3=bs3,
            bs2=bs2,
            num_layers=num_layers,
            study_json=study_json,
        )

    num_experts, hidden_size, inter_size = _infer_qmoe_geometry(model)

    exp_int4_w_sz, exp_int4_s_sz = _int4_bank_sizes(num_layers, num_experts, hidden_size, inter_size, bs4)
    int4_req_meta = _int4_bank_meta_entry(
        num_layers=num_layers,
        num_experts=num_experts,
        hidden_size=hidden_size,
        inter_size=inter_size,
        bs4=bs4,
        exp_w_sz=exp_int4_w_sz,
        exp_s_sz=exp_int4_s_sz,
        ckpt_fp=req_ckpt_fp,
    )
    valid_bank_pairs: dict[tuple[str, str], tuple[int, int, dict]] = {}
    if layers_4:
        valid_bank_pairs[("qmoe_int4.data", "qmoe_scales.data")] = (exp_int4_w_sz, exp_int4_s_sz, int4_req_meta)
        has_int4_bank = any(
            _is_valid_qmoe_bank_pair(
                d,
                "qmoe_int4.data",
                "qmoe_scales.data",
                exp_int4_w_sz,
                exp_int4_s_sz,
                req_meta=int4_req_meta,
                req_ckpt_fp=req_ckpt_fp,
                require_fp=req_ckpt_fp is not None,
            )
            for d in [*bank_search_dirs, *pool_candidates]
        )
        if not has_int4_bank:
            if pool_unverifiable:
                raise FileNotFoundError(f"Missing qmoe_int4.data / qmoe_scales.data: {unverifiable_pool_hint}")
            ensure_qmoe_int4_bank(
                effective_pool_dir,
                hf_dir=hf_dir,
                num_layers=num_layers,
                num_experts=num_experts,
                hidden_size=hidden_size,
                inter_size=inter_size,
                bs4=bs4,
                ckpt_fp=req_ckpt_fp,
            )

    needed_bank_specs = _lowbit_bank_specs(
        int3=bool(layers_3),
        int2=bool(layers_2),
        bs3=bs3,
        bs2=bs2,
        num_experts=num_experts,
        hidden_size=hidden_size,
        inter_size=inter_size,
    )

    if needed_bank_specs:
        missing_in_base = []
        for spec in needed_bank_specs:
            _proj, _bits, _bs, _mode, _sm80, w_fn, s_fn, w_sh, s_sh = spec
            exp_w_sz = num_layers * int(np.prod(w_sh))
            exp_s_sz = num_layers * int(np.prod(s_sh)) * 2
            req_meta = _lowbit_bank_meta_entry(spec, num_layers=num_layers, ckpt_fp=req_ckpt_fp)
            valid_bank_pairs[(w_fn, s_fn)] = (exp_w_sz, exp_s_sz, req_meta)
            if not any(
                _is_valid_qmoe_bank_pair(
                    d,
                    w_fn,
                    s_fn,
                    exp_w_sz,
                    exp_s_sz,
                    req_meta=req_meta,
                    req_ckpt_fp=req_ckpt_fp,
                    require_fp=req_ckpt_fp is not None,
                )
                for d in bank_search_dirs
            ):
                missing_in_base.append(spec)
        if missing_in_base:
            if pool_unverifiable:
                missing_names = sorted({spec[5] for spec in missing_in_base} | {spec[6] for spec in missing_in_base})
                raise FileNotFoundError(f"Missing QMoE bank files {missing_names}: {unverifiable_pool_hint}")
            ensure_qmoe_banks(
                effective_pool_dir, missing_in_base, hf_dir=hf_dir, num_layers=num_layers, ckpt_fp=req_ckpt_fp
            )

    _layer_recipe, needed_banks = rewrite_qmoe_layers(model, layers_4, layers_3, layers_2, bs4=bs4, bs3=bs3, bs2=bs2)
    offload_check = prepare_qmoe_for_offload(model)
    if offload_check["rejected"] and offload_mode == "required":
        first = next(iter(offload_check["rejected"]))
        reasons = "; ".join(offload_check["rejected"][first])
        raise ValueError(
            f"{len(offload_check['rejected'])} of {num_layers} QMoE nodes cannot be offloaded: "
            f"first, {node_label(offload_check['nodes'][first], first)}: {reasons}"
        )

    resolved_profile: Path | None = None
    if expert_profile is not None:
        if not expert_profile.is_file():
            raise FileNotFoundError(f"--expert-profile not found: {expert_profile}")
        resolved_profile = expert_profile.resolve()
    elif procedural_prof is not None and procedural_prof.is_file():
        resolved_profile = procedural_prof.resolve()
    elif base_pkg_resolved is not None and (base_pkg_resolved / EXPERT_PROFILE_NAME).is_file():
        resolved_profile = (base_pkg_resolved / EXPERT_PROFILE_NAME).resolve()

    explicit_offload_entries: dict[str, str] | None = None
    if offload_mode is not None or target_resident_slots is not None or total_resident_slots is not None:
        eff_mode = offload_mode or "required"
        node_overrides_str: str | None = None
        if total_resident_slots is not None or target_resident_slots is not None:
            if resolved_profile is not None and (
                total_resident_slots is not None or uniform_profile_slots or min_slots_per_layer is not None
            ):
                tot = total_resident_slots if total_resident_slots is not None else target_resident_slots * num_layers
                plan = load_expert_profile_plan(
                    resolved_profile,
                    num_layers=num_layers,
                    num_experts=num_experts,
                    total_slots=tot,
                    min_slots_per_layer=4 if min_slots_per_layer is None else min_slots_per_layer,
                    uniform=uniform_profile_slots,
                )
                caps = {offload_check["nodes"][i]: len(plan[i]) for i in range(num_layers)}
            else:
                if target_resident_slots is None:
                    raise ValueError("--total-resident-slots requires --expert-profile")
                caps = dict.fromkeys(offload_check["nodes"], target_resident_slots)
            node_overrides_str = format_node_overrides(caps)
        explicit_offload_entries = offload_session_options(
            mode=eff_mode,
            placement=offload_placement,
            device_expert_bytes=device_expert_bytes,
            host_expert_bytes=host_expert_bytes,
            popularity_file=EXPERT_PROFILE_NAME if resolved_profile is not None else None,
            node_overrides=node_overrides_str,
            peer_device_ids=peer_device_ids,
            peer_device_expert_bytes=peer_device_expert_bytes,
        )
    elif (
        device_expert_bytes is not None
        or host_expert_bytes is not None
        or peer_device_ids is not None
        or peer_device_expert_bytes is not None
    ):
        explicit_offload_entries = {}
        if device_expert_bytes is not None:
            explicit_offload_entries["session.moe.offload.device_expert_bytes"] = str(budget_bytes(device_expert_bytes))
        if host_expert_bytes is not None:
            explicit_offload_entries["session.moe.offload.host_expert_bytes"] = str(budget_bytes(host_expert_bytes))
        if peer_device_ids is not None:
            explicit_offload_entries["session.moe.offload.peer_device_ids"] = peer_device_ids
        if peer_device_expert_bytes is not None:
            explicit_offload_entries["session.moe.offload.peer_device_expert_bytes"] = str(
                budget_bytes(peer_device_expert_bytes)
            )

    if base_pkg_resolved is not None and (base_pkg_resolved / "genai_config.json").is_file():
        config = json.loads((base_pkg_resolved / "genai_config.json").read_text())
    else:
        config = default_base_genai_config(arch=arch, dflash_arch=dflash_arch)

    loaded_profiles = (
        load_runtime_profiles_from_json(runtime_profiles_json) if runtime_profiles_json is not None else None
    )
    configure_rc5_genai_config(
        config,
        has_int3_layers=len(layers_3) > 0,
        prefill_chunk=prefill_chunk,
        stop_token_ids=stop_token_ids,
        include_runtime_profiles=True,
        offload_entries=explicit_offload_entries,
        parallel_devices=parallel_devices,
        x_int4=len(layers_4),
        y_int3=len(layers_3),
        z_int2=len(layers_2),
        bs4=bs4,
        bs3=bs3,
        bs2=bs2,
        capacity=capacity,
        tactic_cache_dir=tactic_cache_dir,
        popularity_file=EXPERT_PROFILE_NAME if resolved_profile is not None else None,
        arch=arch,
        dflash_arch=dflash_arch,
        clean_package=clean_package,
        runtime_profiles=loaded_profiles,
    )

    if base_pkg_resolved is not None:
        skip_root = {
            "model.onnx",
            "model_2k.onnx",
            "model_8k.onnx",
            "model_16k.onnx",
            "model_32k.onnx",
            "model_64k.onnx",
            "model_128k.onnx",
            "model_256k.onnx",
            "model_dynamic_ctx.onnx",
            "model_int8kv.onnx",
            "model_2k.onnx.matmulnbits_fpa_intb.tsv",
            "model_8k.onnx.matmulnbits_fpa_intb.tsv",
            "model_16k.onnx.matmulnbits_fpa_intb.tsv",
            "model_32k.onnx.matmulnbits_fpa_intb.tsv",
            "model_64k.onnx.matmulnbits_fpa_intb.tsv",
            "model_128k.onnx.matmulnbits_fpa_intb.tsv",
            "model_256k.onnx.matmulnbits_fpa_intb.tsv",
            "model_dynamic_ctx.onnx.matmulnbits_fpa_intb.tsv",
            "model_int8kv.onnx.matmulnbits_fpa_intb.tsv",
            "package_manifest.json",
            "genai_config.json",
        }
        qmoe_data_files = {
            p.name
            for p in base_pkg_resolved.iterdir()
            if p.is_file() and (p.name.startswith("qmoe_") and p.name.endswith(".data"))
        }
        skip_root.update(qmoe_data_files)
        skip_root.add(QMOE_BANK_METADATA_NAME)

        copied_suffixes = () if clean_package else (".tsv",)
        copied_names = (
            ("weights_pool.txt",)
            if (clean_package and not _defer_clean_finalize)
            else (
                "weights_pool.txt",
                "bank_metadata.json",
            )
        )

        for p in sorted(base_pkg_resolved.iterdir()):
            if p.is_file() and p.name not in skip_root and not p.name.endswith(".lock"):
                if clean_package and is_clean_package_removable_file(p.name):
                    if not (_defer_clean_finalize and p.name == "bank_metadata.json"):
                        continue
                if p.name in copied_names or p.name.endswith(copied_suffixes):
                    shutil.copy2(p, out_pkg / p.name)
                else:
                    link_file(p, out_pkg / p.name, copy=copy)

        if (base_pkg_resolved / "ple").is_dir():
            for p in sorted((base_pkg_resolved / "ple").iterdir()):
                if p.is_file():
                    link_file(p, out_pkg / "ple" / p.name, copy=copy)

    if not clean_package:
        src_prov_dir = (
            (base_pkg_resolved / "provider")
            if (base_pkg_resolved is not None and (base_pkg_resolved / "provider").is_dir())
            else (
                reuse_resolved / "provider"
                if (reuse_resolved is not None and (reuse_resolved / "provider").is_dir())
                else None
            )
        )
        if src_prov_dir is not None and src_prov_dir.is_dir():
            for p in sorted(src_prov_dir.iterdir()):
                if p.is_file():
                    shutil.copy2(p, out_pkg / "provider" / p.name)
        elif ort_lib_dir is None:
            for cand_dir in DEFAULT_ORT_LIB_DIRS:
                if cand_dir.is_dir() and (cand_dir / "libonnxruntime_providers_cuda.so").exists():
                    ort_lib_dir = cand_dir
                    break

        if ort_lib_dir is not None and ort_lib_dir.is_dir():
            for name in (
                "libonnxruntime.so",
                "libonnxruntime.so.1",
                "libonnxruntime.so.1.32.0",
                "libonnxruntime_providers_cuda.so",
                "libonnxruntime_providers_shared.so",
            ):
                p = ort_lib_dir / name
                if p.exists():
                    shutil.copy2(p.resolve(), out_pkg / "provider" / name)
        if provider_lib is not None and provider_lib.is_file():
            shutil.copy2(provider_lib.resolve(), out_pkg / "provider" / provider_lib.name)
        if plane_lib is not None and plane_lib.is_file():
            shutil.copy2(plane_lib.resolve(), out_pkg / PACKAGED_PLANE_LIBRARY)
            # A --base-pkg config can name another plane binary (e.g. a legacy libqwen38_plane.so copied along with
            # provider/*); point it at the replacement that was just emitted.
            config["model"].setdefault("qwen4_graph", {})["plane_library"] = PACKAGED_PLANE_LIBRARY
        elif not (out_pkg / PACKAGED_PLANE_LIBRARY).exists():
            for cand_plane in DEFAULT_PLANE_LIB_CANDIDATES:
                if cand_plane.is_file():
                    shutil.copy2(cand_plane.resolve(), out_pkg / PACKAGED_PLANE_LIBRARY)
                    break

    if resolved_profile is not None and not (out_pkg / EXPERT_PROFILE_NAME).exists():
        link_file(resolved_profile, out_pkg / EXPERT_PROFILE_NAME, copy=copy)

    pkg_qmoe_meta: dict[str, dict] = {}
    for (w_fn, s_fn), (exp_w_sz, exp_s_sz, req_meta) in sorted(valid_bank_pairs.items()):
        if w_fn not in needed_banks and s_fn not in needed_banks:
            continue
        chosen_dir: Path | None = None
        for cand_dir in (*bank_search_dirs, *pool_candidates):
            if _is_valid_qmoe_bank_pair(
                cand_dir,
                w_fn,
                s_fn,
                exp_w_sz,
                exp_s_sz,
                req_meta=req_meta,
                req_ckpt_fp=req_ckpt_fp,
                require_fp=req_ckpt_fp is not None,
            ):
                chosen_dir = cand_dir
                break
        if chosen_dir is None:
            raise FileNotFoundError(
                f"Required valid QMoE bank pair ({w_fn}, {s_fn}) not found in {bank_search_dirs} or {effective_pool_dir}"
            )
        link_file(chosen_dir / w_fn, out_pkg / w_fn, copy=copy)
        link_file(chosen_dir / s_fn, out_pkg / s_fn, copy=copy)
        cand_meta = _load_qmoe_bank_metadata(chosen_dir).get(w_fn)
        pkg_qmoe_meta[w_fn] = dict(cand_meta) if isinstance(cand_meta, dict) else dict(req_meta)
    if pkg_qmoe_meta and (not clean_package or _defer_clean_finalize):
        _save_qmoe_bank_metadata(out_pkg, pkg_qmoe_meta)

    target_filename = capacity.graph_filename if capacity else "model.onnx"
    onnx.save_model(model, str(out_pkg / target_filename), save_as_external_data=False)

    built_tiers: list[str] = [target_filename if capacity else "unified_32k_128k_256k"]
    for tier in context_tiers:
        t_norm = tier.strip().lower()
        if not t_norm or t_norm in ("unified", "all"):
            continue
        if t_norm not in CONTEXT_TIERS:
            raise ValueError(f"Unknown context tier {tier!r}; choose from {sorted(CONTEXT_TIERS)}")
        kv_cap, st_cap = CONTEXT_TIERS[t_norm]
        m_tier = build_context_tier_model(model, kv_cap, st_cap)
        onnx.save_model(m_tier, str(out_pkg / f"model_{t_norm}.onnx"), save_as_external_data=False)
        built_tiers.append(t_norm)

    resolve_runtime_profile_graphs(config, {p.name for p in out_pkg.glob("*.onnx")})
    (out_pkg / "genai_config.json").write_text(json.dumps(config, indent=2) + "\n")

    sz_info = compute_package_referenced_size(out_pkg, target_filename)
    ref_manifest = (
        json.loads((base_pkg_resolved / "package_manifest.json").read_text())
        if (base_pkg_resolved is not None and (base_pkg_resolved / "package_manifest.json").is_file())
        else {}
    )
    vram_info = estimate_peak_vram_and_thresholds(
        len(layers_4),
        len(layers_3),
        len(layers_2),
        bs4=bs4,
        bs3=bs3,
        bs2=bs2,
        num_experts=num_experts,
        hidden_size=hidden_size,
        inter_size=inter_size,
    )
    manifest = {
        "variant": out_pkg.name,
        "qmoe_recipe": {
            "x_int4": len(layers_4),
            "y_int3": len(layers_3),
            "z_int2": len(layers_2),
            "bit_sum": 4 * len(layers_4) + 3 * len(layers_3) + 2 * len(layers_2),
            "avg_bits": round((4 * len(layers_4) + 3 * len(layers_3) + 2 * len(layers_2)) / float(num_layers), 4),
            "bs4": bs4,
            "bs3": bs3,
            "bs2": bs2,
            "kl_mode": resolved_kl_mode,
            "int4_layers": layers_4,
            "int3_layers": layers_3,
            "int2_layers": layers_2,
            **(extra_meta or {}),
        },
        "size_breakdown": sz_info,
        "vram_requirements": vram_info,
        "context_tiers": built_tiers,
        "supports_gpu_and_qmoe_offload": True,
        "router_weights_cleared": offload_check["router_weights_cleared"],
        "speculative_prefix_commit": ref_manifest.get("speculative_prefix_commit", SPC_MANIFEST_VALUE),
        "router_gate_up_proj": ref_manifest.get(
            "router_gate_up_proj",
            {
                "op": "com.microsoft::RouterGateUpProj",
                "activation": "swiglu",
                "fused_layers": fused_routers or 48,
                "ort_prs": ["#33650", "#32126"],
            },
        ),
        "prefill_config_in_rc5": dict(
            config.get("model", {}).get("qwen4_graph", {}).get("prefill", RC5_PREFILL_CONFIG)
        ),
    }
    if capacity is not None:
        manifest["position_config"] = position_config(
            rope_config, capacity.positional_rows, capacity.positional_rows, capacity
        )
        manifest["vram_requirements"] = {
            "qualification_required": True,
            "note": "The original 128K/256K profile estimator is not admission data for an explicit context export.",
        }
        manifest["export_dependencies"] = {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "onnx": onnx.__version__,
        }
        manifest["exporter_sources_sha256"] = {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("build_package.py", "graph_builder.py", "rope.py", "precision_options.py", "package_config.py")
        }
        if reuse_resolved is not None:
            manifest["reused_bank_provenance"] = {
                "source": str(_reuse_source or reuse_resolved),
                "metadata_sha256": {
                    name: hashlib.sha256((reuse_resolved / name).read_bytes()).hexdigest()
                    for name in ("package_manifest.json", "bank_metadata.json")
                    if (reuse_resolved / name).is_file()
                },
                "quantized_banks": sorted(needed_banks),
            }
    if len(layers_3) > 0:
        manifest["decoder_session_options_added_in_rc5"] = dict(INT3_DEQUANT_SESSION_OPTIONS)
    if "ort_provider" in ref_manifest:
        manifest["ort_provider"] = ref_manifest["ort_provider"]

    if not clean_package or _defer_clean_finalize:
        (out_pkg / "package_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if clean_package and not _defer_clean_finalize:
        finalize_clean_package_dir(out_pkg, tactic_cache_dir=tactic_cache_dir)

    if _staged_outputs is not None:
        _staged_outputs[destination] = out_pkg
    else:
        _publish_package_output(out_pkg, destination)
        out_pkg = destination
        _link_package_root(out_pkg, link_root)

    print(
        f"Built {out_pkg.name} (x={len(layers_4)}, y={len(layers_3)}, z={len(layers_2)}, kl_mode={resolved_kl_mode}, "
        f"avg={(4 * len(layers_4) + 3 * len(layers_3) + 2 * len(layers_2)) / float(num_layers):.3f}b): "
        f"Total={sz_info['total_gib']:.3f} GiB ({sz_info['total_gb']:.3f} GB), "
        f"QMoE={sz_info['qmoe_total_gib']:.3f} GiB (W={sz_info['qmoe_weights_gib']:.3f}, S={sz_info['qmoe_scales_gib']:.3f}) "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )
    return manifest


@wraps(_build_rc5_package)
def build_rc5_package(out_pkg: Path, base_pkg: Path | None = None, **kwargs) -> dict:
    with ExitStack() as cleanup:
        return _build_rc5_package(out_pkg, base_pkg, _output_cleanup=cleanup, **kwargs)


def _infer_qmoe_recipe_from_model(model: onnx.ModelProto) -> tuple[int, int, int, int, int, int]:
    x_int4 = y_int3 = z_int2 = 0
    bs4, bs3, bs2 = 32, 64, 64
    for n in qmoe_nodes(model):
        bits = int(qmoe_attribute(n, "expert_weight_bits", 4))
        bs = int(qmoe_attribute(n, "block_size", 32 if bits == 4 else 64))
        if bits == 4:
            x_int4 += 1
            bs4 = bs
        elif bits == 3:
            y_int3 += 1
            bs3 = bs
        elif bits == 2:
            z_int2 += 1
            bs2 = bs
        else:
            raise ValueError(f"Unsupported QMoE expert_weight_bits={bits} in {n.name}")
    return x_int4, y_int3, z_int2, bs4, bs3, bs2


def _clean_package_inventory(src_root: Path, config: dict, int8kv_filename: str | None) -> tuple[set[str], set[str]]:
    """Return the package-relative `(linked, copied_text)` assets a clean package exported with `config` needs.

    The inventory covers what the runtime can open under the effective base config and under every runtime profile
    overlay: the target graphs and their context-tier / multi-draft companions, the embedding, DFlash2 and MTP graphs,
    the head and fold graphs (with their tier companions), the separate prefill graphs, the weights pool, the QSA
    constants and the PLE table with the files they name, and the expert popularity files selected by any profile.
    Every external tensor of every graph is resolved relative to that graph, nested tensors (subgraphs, `Constant`
    attributes, sparse initializers) included. Every name must be package-relative.
    """
    model_views = [config.get("model", {})]
    for prof_entry in config.get("runtime_profiles", []):
        model_views.append(prof_entry.get("overlay", {}).get("model", {}))

    def text(value) -> str:
        return value if isinstance(value, str) else ""

    def section(model_sec: dict, *keys: str) -> dict:
        node = model_sec
        for key in keys:
            node = node.get(key) if isinstance(node, dict) else None
        return node if isinstance(node, dict) else {}

    graphs: set[str] = set()
    target_graphs: set[str] = set()
    embedding_graphs: set[str] = set()
    manifests: dict[str, set[str]] = {"weights_pool": set(), "constants": set(), "ple_table": set()}
    popularity_files: set[str] = set()
    for model_sec in model_views:
        dec = text(section(model_sec, "decoder").get("filename"))
        if dec:
            target_graphs.add(package_relative_name(dec, "model.decoder.filename"))
        emb = text(section(model_sec, "embedding").get("filename"))
        if emb:
            embedding_graphs.add(package_relative_name(emb, "model.embedding.filename"))
        for keys in (("dflash2",), ("dspark",), ("mtp",), ("qwen4_graph", "fold", "head_r2")):
            fn = text(section(model_sec, *keys).get("filename"))
            if fn:
                graphs.add(package_relative_name(fn, f"model.{'.'.join(keys)}.filename"))
        head = section(model_sec, "qwen4_graph", "head")
        for key in ("filename_s1", "filename_s2"):
            if text(head.get(key)):
                graphs.add(package_relative_name(head[key], f"model.qwen4_graph.head.{key}"))
        prefill = section(model_sec, "qwen4_graph", "prefill")
        for key in ("dense", "head_kv"):
            fn = text(section(prefill, key).get("filename"))
            if fn:
                graphs.add(package_relative_name(fn, f"model.qwen4_graph.prefill.{key}.filename"))
        for key in ("weights_pool", "constants"):
            if text(prefill.get(key)):
                manifests[key].add(package_relative_name(prefill[key], f"model.qwen4_graph.prefill.{key}"))
        ple = text(section(model_sec, "qwen4_graph").get("ple_table"))
        if ple:
            manifests["ple_table"].add(package_relative_name(ple, "model.qwen4_graph.ple_table"))
        for sec_name in ("decoder", "embedding", "dflash2"):
            pop = text(section(model_sec, sec_name, "session_options").get("session.moe.offload.popularity_file"))
            if pop:
                popularity_files.add(package_relative_name(pop, f"model.{sec_name} popularity_file"))
    if int8kv_filename is not None:
        target_graphs.add(int8kv_filename)

    def existing(rel: str) -> bool:
        return (src_root / rel).is_file()

    # Graphs the runtime picks next to a configured one: context tiers, the dynamic-context fallback and the INT8-KV
    # variants (model_<tier>.onnx, mtp_64k.onnx, ...), and the multi-draft target graphs (model_s<n>.onnx, target/).
    tier_suffixes = (*CONTEXT_TIERS, "512k", "1m", "1m_int8kv", "dynamic_ctx", "int8kv")
    for rel in sorted(target_graphs | graphs):
        p = PurePosixPath(rel)
        for suffix in tier_suffixes:
            companion = (p.parent / f"{p.stem}_{suffix}{p.suffix}").as_posix()
            if existing(companion):
                (target_graphs if rel in target_graphs else graphs).add(companion)
    for rel in sorted(target_graphs):
        p = PurePosixPath(rel)
        for drafts in (2, 3, 4):
            for companion in ((p.parent / f"model_s{drafts}.onnx").as_posix(), f"target/model_s{drafts}.onnx"):
                if existing(companion):
                    graphs.add(companion)
    graphs |= target_graphs | embedding_graphs

    linked: set[str] = set(graphs)
    copied_text: set[str] = set()
    for rel in sorted(graphs):
        graph_src = _resolve_inside_root(src_root, rel, f"ONNX graph {rel}")
        if not graph_src.is_file():
            raise FileNotFoundError(f"Missing required ONNX graph in {src_root}: {rel}")
        m_proto = onnx.load(str(graph_src), load_external_data=False)
        linked |= set(model_external_data_files(m_proto, rel))
    for rel in sorted(embedding_graphs):
        if existing(f"{rel}.data"):
            linked.add(f"{rel}.data")

    def manifest_lines(rel: str, label: str) -> list[list[str]]:
        manifest_src = _resolve_inside_root(src_root, rel, label)
        if not manifest_src.is_file():
            raise FileNotFoundError(f"Missing {label} file in {src_root}: {rel}")
        copied_text.add(rel)
        return [ln.split() for ln in manifest_src.read_text(encoding="utf-8").splitlines()]

    for rel in sorted(manifests["weights_pool"]):
        for parts in manifest_lines(rel, "weights_pool"):
            if len(parts) >= 8 and parts[0] == "pool":
                linked.add(package_relative_name(parts[-1], f"weights_pool {rel} pool file"))
    for rel in sorted(manifests["constants"]):
        for parts in manifest_lines(rel, "QSA constants"):
            if len(parts) >= 2 and parts[0] == "file":
                linked.add(package_relative_name(parts[1], f"QSA constants {rel} file"))
    for rel in sorted(manifests["ple_table"]):
        for parts in manifest_lines(rel, "ple_table"):
            if len(parts) >= 4 and parts[0] == "shard":
                linked.add(package_relative_name(parts[1], f"ple_table {rel} shard"))

    linked |= popularity_files
    if not popularity_files and existing(EXPERT_PROFILE_NAME):
        linked.add(EXPERT_PROFILE_NAME)
    for tok_fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        if existing(tok_fn):
            linked.add(tok_fn)
    return linked - copied_text, copied_text


# IDs of the runtime profiles the exporters generate (`gpu-128k`, `integrated-gpu-256k-b2`, `consumer-gpu-16g-host-48g`,
# ...). Clean export regenerates its standard tiers, so a source profile with one of these IDs that the export does not
# produce was omitted on purpose.
_STANDARD_RUNTIME_PROFILE_ID = re.compile(
    r"(?:integrated-)?gpu-(?:32k|64k|128k|256k(?:-b[248])?)"
    r"|consumer-gpu-(?:16g(?:-host-48g)?|24g(?:-host-64g)?|32g(?:-host-64g)?|30g-ram-48g-32k(?:-full)?)"
)


def _profile_eligibilities_intersect(a: dict, b: dict) -> bool:
    """Match the runtime's profile eligibility checks, including physically possible memory combinations."""

    def lower(key: str) -> int:
        return max(a.get(key, 0), b.get(key, 0))

    def upper(key: str) -> int:
        return min(a.get(key, 2**64 - 1), b.get(key, 2**64 - 1))

    def integrated(eligibility: dict):
        # The runtime accepts `is_integrated_device` as an alias of `is_integrated` and, like its JSON reader, keeps the
        # value of whichever spelling comes last.
        value = None
        for key, item in eligibility.items():
            if key in ("is_integrated", "is_integrated_device"):
                value = item
        return value

    minimum_free = lower("minimum_free_device_memory_bytes")
    minimum_host = max(lower("minimum_effective_host_memory_bytes"), lower("minimum_available_host_memory_bytes"))
    maximum_total = upper("maximum_total_device_memory_bytes")
    integrated_pair = (integrated(a), integrated(b))
    return (
        lower("minimum_total_device_memory_bytes") <= maximum_total
        and minimum_free <= min(upper("maximum_free_device_memory_bytes"), maximum_total)
        and minimum_host <= upper("maximum_effective_host_memory_bytes")
        and (None in integrated_pair or integrated_pair[0] == integrated_pair[1])
    )


def _rename_path(src: Path, dst: Path) -> None:
    """Rename `src` to `dst`, retrying briefly on Windows where scanners can momentarily lock a new directory."""
    for attempt in range(10):
        try:
            src.rename(dst)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 9:
                raise
            time.sleep(0.05 * (attempt + 1))


def _checkpoint_quantizer(hf_dir: Path, batch_rows: int = 8192) -> Callable:
    """Returns the quantize(names, bits, search_scales, moments) of apply_fused_kernels for a Hugging Face checkpoint.

    With `moments`, E[x x^T] of the inputs x of the weight, it compensates the rounding errors (see `dense_calibration`).

    It quantizes `batch_rows` output rows at a time, a multiple of the 16 that are packed together: the scale search keeps
    several copies of its weights, for a whole LM head more than 10 GiB.
    """
    reader = HFCheckpointReader(hf_dir, require_checkpoint=True)

    def quantize(
        names: list[str], bits: int, search_scales: bool, moments: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        weight = torch.cat([reader.read_tensor(name) for name in names])
        feedback = None
        if moments is not None:
            if moments.shape != (weight.shape[1], weight.shape[1]):
                raise ValueError(f"the statistics for {names[0]} have shape {moments.shape}")
            feedback = feedback_factor(
                torch.from_numpy(moments).to("cuda" if torch.cuda.is_available() else "cpu"),
                name=names[0],
            )
        batches = [
            fast_quant_prepack_batch(rows, bits=bits, search_scales=search_scales, feedback=feedback)
            for rows in weight.split(batch_rows)
        ]
        blocks, scales = (torch.cat(parts) for parts in zip(*batches, strict=True))
        return blocks.numpy(), scales.view(torch.uint16).numpy()

    return quantize


def export_clean_package(
    src_pkg: Path,
    out_pkg: Path,
    *,
    copy: bool = False,
    link_root: Path | None = None,
    tactic_cache_dir: Path | None = None,
    prefill_chunk: int | None = None,
    stop_token_ids: list[int] | None = None,
    offload_mode: str | None = None,
    offload_placement: str = "adaptive",
    device_expert_bytes: str | None = None,
    host_expert_bytes: str | None = None,
    external_data_layout: str = "per-model",
    consolidate_data_files: bool = True,
    ple_num_files: int | None = None,
    runtime_profiles_json: Path | None = None,
    fused_kernels: bool = False,
    int4_dense_hf_dir: Path | None = None,
    dense_calibration: Path | None = None,
    dflash_dir: Path | None = None,
) -> dict:
    """Export a clean runtime-only model package from an existing built Qwen3.8-Flash-Next package directory.

    Retains only runtime-required graphs, weight/PLE shards, shared weight/PLE manifests, `expert-profile.bin`,
    tokenizer/chat-template assets, and a normalized `genai_config.json` with full `runtime_profiles`.
    Export profiles take precedence over source profiles with duplicate IDs or overlapping eligibility.
    Excludes `provider/*`, `*.tsv`, `*.lock`, `bank_metadata.json`, `qmoe_bank_metadata.json`,
    `package_manifest.json`, and `generation_config.json`.

    `fused_kernels` rewrites the exported graphs for the fused CUDA kernels (see `fused_kernels.apply_fused_kernels`). Such
    an export keeps the Engine section of the source package and, without `runtime_profiles_json`, its runtime profiles.
    `int4_dense_hf_dir` is the checkpoint the package was built from; with it, `fused_kernels` also converts dense projections
    to INT4. `dense_calibration` has the statistics of `calibrate_qwen4_dense.py` to compensate their rounding errors with.
    `dflash_dir` is a DFlash2 checkpoint for the same target that replaces the drafter of the package.
    """
    t0 = time.time()
    src_root = Path(src_pkg).expanduser().resolve()
    if not src_root.is_dir():
        raise FileNotFoundError(f"Source package directory does not exist: {src_root}")
    if tactic_cache_dir is not None:
        cache = tactic_cache_dir.resolve()
        for model_path in (out_pkg, src_root):
            root = model_path.resolve()
            if cache == root or cache.is_relative_to(root) or root.is_relative_to(cache):
                raise ValueError("--tactic-cache-dir must be outside and separate from all model directories")
    out_resolved = reject_output_overlap(
        out_pkg,
        {
            "--clean-from": src_root,
            "--tactic-cache-dir": tactic_cache_dir,
            "--hf-dir": int4_dense_hf_dir,
            "--dense-calibration": dense_calibration,
            "--dflash-dir": dflash_dir,
        },
    )
    moments = InputMoments(dense_calibration) if dense_calibration is not None else None

    src_cfg_path = src_root / "genai_config.json"
    if not src_cfg_path.is_file():
        raise FileNotFoundError(f"Missing genai_config.json in {src_root}")
    src_cfg = json.loads(src_cfg_path.read_text(encoding="utf-8"))
    if dflash_dir is not None:
        check_drafter(dflash_dir, src_root)
    if fused_kernels and runtime_profiles_json is None and src_cfg.get("runtime_profiles"):
        runtime_profiles_json = src_cfg_path
    src_model_sec = src_cfg.get("model", {})
    dec_filename = package_relative_name(
        src_model_sec.get("decoder", {}).get("filename", "model.onnx"), "model.decoder.filename"
    )
    dec_path = _resolve_inside_root(src_root, dec_filename, "model.decoder.filename")
    if not dec_path.is_file():
        raise FileNotFoundError(f"Missing target decoder graph in {src_root}: {dec_filename}")

    model = onnx.load(str(dec_path), load_external_data=False)
    is_gguf = any(n.op_type in ("MoEPacked", "MatMulPacked", "GatherPacked") for n in model.graph.node)
    int8kv_filename = "model_int8kv.onnx" if (src_root / "model_int8kv.onnx").is_file() else None
    # Full-device profiles keep the configured decoder (which may be nested); only a source whose default decoder is
    # the INT8-KV offload variant falls back to the root FP decoder.
    base_dec_filename = "model.onnx" if dec_filename == int8kv_filename else dec_filename

    arch, dflash_arch = _recover_base_pkg_arch(src_root, model, None, None)
    popularity_file = existing_popularity_file(src_root, src_cfg)
    config = default_base_genai_config(arch, dflash_arch)
    for top_key in ("bos_token_id", "eos_token_id", "pad_token_id", "vocab_size", "context_length"):
        if top_key in src_model_sec:
            config["model"][top_key] = json.loads(json.dumps(src_model_sec[top_key]))
    if "embedding" in src_model_sec:
        config["model"]["embedding"] = json.loads(json.dumps(src_model_sec["embedding"]))
    else:
        config["model"].pop("embedding", None)
    if "dflash2" in src_model_sec:
        config["model"]["dflash2"] = json.loads(json.dumps(src_model_sec["dflash2"]))
    else:
        config["model"].pop("dflash2", None)
    src_model_sec = json.loads(json.dumps(src_model_sec))
    normalize_qwen4_graph_section(src_model_sec)
    src_qwen = src_model_sec.get("qwen4_graph")
    if isinstance(src_qwen, dict):
        config["model"]["qwen4_graph"] = json.loads(json.dumps(src_qwen))
    config["model"]["decoder"]["filename"] = dec_filename

    src_dec_opts = src_model_sec.get("decoder", {}).get("session_options", {})
    for opt_key, opt_val in src_dec_opts.items():
        if opt_key.startswith("ep.cuda.") and opt_key not in (
            "ep.cuda.gemm_tactic_cache_to_model",
            "ep.cuda.gemm_tactic_cache_dir",
        ):
            config["model"]["decoder"]["session_options"][opt_key] = str(opt_val)

    if is_gguf:
        for token_key, token_val in PROTOCOL_BOUNDARY_TOKEN_IDS.items():
            config["model"][token_key] = token_val
        config["model"]["decoder"]["session_options"].pop("ep.cuda.qmoe_int_dequant_max_scratch_bytes", None)
        config["model"]["decoder"]["session_options"].pop("ep.cuda.qmoe_row_tile_size", None)
        qwen = config["model"].setdefault("qwen4_graph", {})
        migrate_qwen4_graph_config(qwen)
        prefill = qwen.setdefault("prefill", {})
        if prefill.get("enabled", True):
            prefill["chunk"] = RC5_PREFILL_CONFIG["chunk"] if prefill_chunk is None else prefill_chunk
            prefill["warmup_lengths"] = [w for w in RC5_PREFILL_CONFIG["warmup_lengths"] if w <= int(prefill["chunk"])]
        if stop_token_ids is not None:
            config["model"]["eos_token_id"] = list(stop_token_ids)
        config["engine"] = json.loads(json.dumps(DEFAULT_ENGINE_CONFIG))
        config.setdefault("search", {})["max_length"] = DEFAULT_MAX_CONTEXT_LENGTH

        kv_vi = next((vi for vi in model.graph.input if re.match(r"^past_key_values\.\d+\.key$", vi.name)), None)
        kv_elem = kv_vi.type.tensor_type.elem_type if kv_vi is not None else TensorProto.INT8
        kv_dtype = "fp16" if kv_elem == TensorProto.FLOAT16 else ("bf16" if kv_elem == TensorProto.BFLOAT16 else "int8")
        src_manifest = (
            json.loads((src_root / "package_manifest.json").read_text(encoding="utf-8"))
            if (src_root / "package_manifest.json").is_file()
            else {}
        )
        prev_vram = src_manifest.get("vram_and_blocks", {})
        if isinstance(prev_vram, dict) and "total_weight_bytes" in prev_vram:
            total_weight_bytes = int(prev_vram["total_weight_bytes"])
        else:
            stats = compute_gguf_model_weight_stats(model)
            total_weight_bytes = int(stats["gguf_bytes"]) + int(stats["non_gguf_bytes"])
        prefill_chunk_long = int(prefill.get("chunk", RC5_PREFILL_CONFIG["chunk"]))
        if runtime_profiles_json is not None:
            config["runtime_profiles"] = load_runtime_profiles_from_json(runtime_profiles_json)
        else:
            if int8kv_filename is not None:
                config["model"]["decoder"]["filename"] = base_dec_filename
            config["runtime_profiles"] = default_gguf_runtime_profiles(
                total_weight_bytes,
                None if int8kv_filename is not None else dec_filename,
                kv_cache_dtype=kv_dtype,
                prefill_chunk_32k=4096,
                prefill_chunk_long=prefill_chunk_long,
                offload_decoder_filename=int8kv_filename,
                clean_package=True,
                popularity_file=popularity_file,
            )
        apply_clean_package_config(config, tactic_cache_dir=tactic_cache_dir)
    else:
        x_int4, y_int3, z_int2, bs4, bs3, bs2 = _infer_qmoe_recipe_from_model(model)
        kv_vi = next((vi for vi in model.graph.input if re.match(r"^past_key_values\.\d+\.key$", vi.name)), None)
        kv_elem = kv_vi.type.tensor_type.elem_type if kv_vi is not None else TensorProto.INT8
        kv_dtype = "fp16" if kv_elem == TensorProto.FLOAT16 else ("bf16" if kv_elem == TensorProto.BFLOAT16 else "int8")
        props = {p.key: p.value for p in model.metadata_props}
        pos_meta = json.loads(props.get("qwen4.position_config") or props.get("qwen38.position_config") or "{}")
        cap_meta = pos_meta.get("capacity")
        inferred_capacity: ContextCapacity | None = None
        if isinstance(cap_meta, dict) and "context_length" in cap_meta and "cache_layout" in cap_meta:
            inferred_capacity = ContextCapacity(int(cap_meta["context_length"]), str(cap_meta["cache_layout"]))

        explicit_offload_entries: dict[str, str] | None = None
        if offload_mode is not None:
            has_prof = (src_root / EXPERT_PROFILE_NAME).is_file()
            explicit_offload_entries = offload_session_options(
                mode=offload_mode,
                placement=offload_placement,
                device_expert_bytes=device_expert_bytes,
                host_expert_bytes=host_expert_bytes,
                popularity_file=EXPERT_PROFILE_NAME if has_prof else None,
            )
        elif device_expert_bytes is not None or host_expert_bytes is not None:
            explicit_offload_entries = {}
            if device_expert_bytes is not None:
                explicit_offload_entries["session.moe.offload.device_expert_bytes"] = str(
                    budget_bytes(device_expert_bytes)
                )
            if host_expert_bytes is not None:
                explicit_offload_entries["session.moe.offload.host_expert_bytes"] = str(budget_bytes(host_expert_bytes))

        loaded_profiles = (
            load_runtime_profiles_from_json(runtime_profiles_json) if runtime_profiles_json is not None else None
        )
        src_dec = src_model_sec.get("decoder", {})
        is_qwen4_35b = int(src_dec.get("num_hidden_layers", 48)) == 40 and int(src_dec.get("hidden_size", 2560)) == 2048
        if is_qwen4_35b and loaded_profiles is None and DEFAULT_QWEN4_35B_RUNTIME_PROFILES_JSON.is_file():
            loaded_profiles = load_runtime_profiles_from_json(DEFAULT_QWEN4_35B_RUNTIME_PROFILES_JSON)
        if int8kv_filename is not None and inferred_capacity is None and loaded_profiles is None:
            config["model"]["decoder"]["filename"] = base_dec_filename
        configure_rc5_genai_config(
            config,
            has_int3_layers=y_int3 > 0,
            prefill_chunk=prefill_chunk,
            stop_token_ids=stop_token_ids,
            include_runtime_profiles=True,
            offload_entries=explicit_offload_entries,
            x_int4=x_int4,
            y_int3=y_int3,
            z_int2=z_int2,
            bs4=bs4,
            bs3=bs3,
            bs2=bs2,
            capacity=inferred_capacity,
            tactic_cache_dir=tactic_cache_dir,
            arch=arch,
            dflash_arch=dflash_arch,
            clean_package=True,
            kv_cache_dtype=kv_dtype,
            offload_decoder_filename=int8kv_filename if inferred_capacity is None else None,
            runtime_profiles=loaded_profiles,
            popularity_file=popularity_file,
        )

    # Explicit, bundled, or generated profiles for this export win; retain compatible source-only IDs. A standard generated
    # tier this export does not produce (such as the short-context `gpu-128k` a clean export omits) is not restored.
    profiles = {p["id"]: p for p in config["runtime_profiles"]}
    omitted_source_profiles: dict[str, list[str]] = {}
    for profile in src_cfg.get("runtime_profiles", []):
        if profile["id"] in profiles:
            continue
        if _STANDARD_RUNTIME_PROFILE_ID.fullmatch(profile["id"]):
            omitted_source_profiles[profile["id"]] = []
            print(
                f"Omitting source runtime profile {profile['id']!r}: it is a standard tier this export does not generate",
                flush=True,
            )
            continue
        conflicts = [
            current_id
            for current_id, current in profiles.items()
            if _profile_eligibilities_intersect(profile["eligibility"], current["eligibility"])
        ]
        if conflicts:
            omitted_source_profiles[profile["id"]] = conflicts
            print(
                f"Omitting source runtime profile {profile['id']!r}: its eligibility overlaps "
                f"export profile(s) {', '.join(repr(c) for c in conflicts)}",
                flush=True,
            )
        else:
            profiles[profile["id"]] = profile
    config["runtime_profiles"] = list(profiles.values())
    apply_clean_package_config(config, tactic_cache_dir=tactic_cache_dir)
    available_graphs = {dec_filename}
    if int8kv_filename is not None:
        available_graphs.add(int8kv_filename)
    resolve_runtime_profile_graphs(config, available_graphs)
    linked_rel_paths, copied_text_rel_paths = _clean_package_inventory(src_root, config, int8kv_filename)
    # Every destination is checked before anything is created or removed: a package-relative name joined to the output
    # root must stay inside it, and must never be one of the source files it is about to be linked from.
    src_files = {
        rel: _resolve_inside_root(src_root, rel, "package asset") for rel in linked_rel_paths | copied_text_rel_paths
    }
    for rel, src_p in src_files.items():
        if not src_p.is_file():
            raise FileNotFoundError(f"Missing required runtime asset in {src_root}: {rel}")
        dst_p = (out_resolved / rel).resolve()
        if dst_p == out_resolved or not dst_p.is_relative_to(out_resolved) or dst_p.is_relative_to(src_root):
            raise ValueError(f"package asset {rel!r} would be written outside {out_resolved}")
    src_stats = {rel: (src_p.stat().st_size, src_p.stat().st_mtime_ns) for rel, src_p in src_files.items()}

    try:
        with ExitStack() as cleanup:
            staging_dir = _stage_package_output(out_resolved, cleanup)
            staging_dir.mkdir()
            for rel in sorted(copied_text_rel_paths):
                dst_p = staging_dir / rel
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_files[rel], dst_p)

            for rel in sorted(linked_rel_paths):
                link_file(src_files[rel], staging_dir / rel, copy=copy)

            if dflash_dir is not None:
                replace_drafter(src_root, staging_dir, config, dflash_dir, fast_quant_prepack_batch)

            if fused_kernels:
                quantize = _checkpoint_quantizer(int4_dense_hf_dir) if int4_dense_hf_dir is not None else None
                fused = apply_fused_kernels(staging_dir, config, quantize, arch.full_attention_interval, moments)
                # The source profiles were written for this base section and inherit what they do not set, such as num_blocks.
                if "engine" in src_cfg:
                    config["engine"] = json.loads(json.dumps(src_cfg["engine"]))
                # The runtime rejects a package in which the eligibilities of two profiles overlap.
                conflicts = [
                    current["id"]
                    for current in config["runtime_profiles"]
                    if current["id"] == SINGLE_REQUEST_PROFILE["id"]
                    or _profile_eligibilities_intersect(current["eligibility"], SINGLE_REQUEST_PROFILE["eligibility"])
                ]
                if not conflicts:
                    config["runtime_profiles"].append(json.loads(json.dumps(SINGLE_REQUEST_PROFILE)))
                elif conflicts != [SINGLE_REQUEST_PROFILE["id"]]:
                    print(
                        f"Not adding runtime profile {SINGLE_REQUEST_PROFILE['id']!r}: its eligibility overlaps "
                        f"{', '.join(repr(c) for c in conflicts)}",
                        flush=True,
                    )
                if adapted := adapt_resident_profiles(config):
                    print("Prompt chunks adapt to the free memory in " + ", ".join(adapted), flush=True)
                print("Fused kernels: " + ", ".join(f"{count} {name}" for name, count in fused.items()), flush=True)

            (staging_dir / "genai_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
            apply_external_data_layout(
                staging_dir,
                external_data_layout=external_data_layout,
                consolidate_data_files=bool(consolidate_data_files),
                ple_num_files=ple_num_files,
                include_bank_metadata=False,
            )
            finalize_clean_package_dir(staging_dir, tactic_cache_dir=tactic_cache_dir)
            changed = sorted(
                rel
                for rel, src_p in src_files.items()
                if (src_p.stat().st_size, src_p.stat().st_mtime_ns) != src_stats[rel]
            )
            if changed:
                raise RuntimeError(f"Exporting the clean package modified source files in {src_root}: {changed}")

            _publish_package_output(staging_dir, out_resolved)
    finally:
        if moments is not None:
            moments.close()

    if link_root is not None and link_root.resolve() != out_resolved.parent.resolve():
        link_root.mkdir(parents=True, exist_ok=True)
        link_path = link_root / out_resolved.name
        if link_path.is_symlink():
            link_path.unlink()
        if not link_path.exists():
            link_path.symlink_to(out_resolved)

    kept_files = sorted(
        p.relative_to(out_resolved).as_posix() for p in out_resolved.rglob("*") if p.is_file() or p.is_symlink()
    )
    print(
        f"Exported clean package {out_resolved.name} from {src_root.name}: "
        f"{len(kept_files)} files, {len(config.get('runtime_profiles', []))} runtime_profiles in {time.time() - t0:.2f}s",
        flush=True,
    )
    return {
        "variant": out_resolved.name,
        "source_package": str(src_root),
        "clean_package": True,
        "files": kept_files,
        "runtime_profiles": [p["id"] for p in config.get("runtime_profiles", [])],
        "omitted_source_profiles": omitted_source_profiles,
    }


def budget_bytes(text: str) -> str:
    value = text.strip()
    if value.lower() == "auto":
        return "auto"
    if re.fullmatch(r"[0-9]+", value) and int(value) <= 2**64 - 1:
        return str(int(value))
    raise argparse.ArgumentTypeError(f"expected 'auto' or a non-negative byte count, got {text!r}")


def parse_xyz_tuple(text: str) -> tuple[int, int, int]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) != 3 or not all(re.fullmatch(r"[0-9]+", p) for p in parts):
        raise argparse.ArgumentTypeError(f"--qmoe-xyz expects 'X,Y,Z' non-negative integers, got {text!r}")
    return int(parts[0]), int(parts[1]), int(parts[2])


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag in REMOVED_OPTIONS:
        ap.add_argument(flag, nargs="?", const="", default=None, help=argparse.SUPPRESS)

    ap.add_argument(
        "--base-pkg",
        "--from-package",
        "--src",
        dest="base_pkg",
        type=Path,
        default=None,
        help="Source/base Qwen3.8-Flash-Next RC5 (or RC4/RC2) package folder",
    )
    ap.add_argument("--out", type=Path, default=None, help="Output package directory (for single-package builds)")
    ap.add_argument(
        "--max-context-length", type=int, default=None, help="Logical context capacity, independent of RoPE scaling"
    )
    ap.add_argument("--rope-config", type=Path, default=None, help="JSON file with explicit target RoPE parameters")
    ap.add_argument("--cache-layout", choices=("unified", "fixed"), default="unified")
    ap.add_argument(
        "--tactic-cache-dir", type=Path, default=None, help="Writable tactic cache outside the model package"
    )
    ap.add_argument(
        "--models-root",
        type=Path,
        default=None,
        help="Parent directory where named preset packages are written when --out is omitted",
    )
    ap.add_argument(
        "--link-root",
        type=Path,
        default=None,
        help="Optional directory (e.g. /data/tlwu) where symlinks to built packages are created",
    )
    ap.add_argument(
        "--name-suffix",
        type=str,
        default="",
        help="Optional suffix appended to preset package folder names (e.g. '_new' for side-by-side testing)",
    )
    ap.add_argument(
        "--preset",
        "--recipe",
        dest="preset",
        type=str,
        default=None,
        help="Predefined RC5 configuration name (e.g. all_int4, top16_44_33_b64, top08_44_33_b64, 2b375_x02_y14_z32_dp23_b64, or 'rc5_all')",
    )
    ap.add_argument(
        "--presets",
        type=str,
        default=None,
        help="Comma-separated list of presets to build into --models-root (or 'rc5_all' for the 4 core RC5 models)",
    )
    ap.add_argument("-x", "--x-int4", type=int, default=None, help="Number of INT4 QMoE layers")
    ap.add_argument("-y", "--y-int3", type=int, default=None, help="Number of INT3 QMoE layers")
    ap.add_argument("-z", "--z-int2", type=int, default=None, help="Number of INT2 QMoE layers")
    ap.add_argument("--qmoe-xyz", type=parse_xyz_tuple, default=None, help="QMoE layer counts as 'X,Y,Z'")
    ap.add_argument("--bs4", type=int, default=32, help="Block size for INT4 QMoE layers (default: 32)")
    ap.add_argument(
        "--bs3", type=int, default=64, choices=(32, 64, 128), help="Block size for INT3 QMoE layers (default: 64)"
    )
    ap.add_argument(
        "--bs2", type=int, default=64, choices=(32, 64, 128), help="Block size for INT2 QMoE layers (default: 64)"
    )
    ap.add_argument(
        "--kl-mode",
        choices=KL_MODES,
        default="auto",
        help="KL-similarity layer sorting/partitioning mode: auto (default), rank, dp23, dp3, dp2, or dp4",
    )
    ap.add_argument(
        "--kl-study-json", type=Path, default=None, help="Optional JSON file with custom 48-layer KL study results"
    )
    ap.add_argument(
        "--pool-dir", type=Path, default=None, help="Directory holding shared low-bit QMoE bank .data files"
    )
    ap.add_argument(
        "--hf-dir",
        type=Path,
        default=None,
        help=f"Target Hugging Face checkpoint directory (default: {DEFAULT_HF_DIR})",
    )
    ap.add_argument(
        "--dflash-dir",
        type=Path,
        default=None,
        help=f"DFlash2 Hugging Face checkpoint directory (default: {DEFAULT_DFLASH_DIR}). With --clean-from, the drafter that "
        "replaces the one of the package",
    )
    ap.add_argument(
        "--reuse-banks-from",
        type=Path,
        default=None,
        help="Optional directory of previously quantized binary .data / ple/ banks to hard-link across multi-preset builds",
    )
    ap.add_argument(
        "--kv-scale-file",
        type=Path,
        default=None,
        help="Calibrated per-channel INT8 KV scale JSON file. Optional for Qwen3.8-Flash-Next (defaults to its embedded "
        "calibrated scales); required for other architectures such as Qwen4-35B-A3B, whose INT8 K/V cache has no "
        "built-in calibration",
    )
    ap.add_argument("--expert-profile", type=Path, default=None, help="STRP v1 expert-profile.bin file")
    ap.add_argument("--provider-lib", type=Path, default=None, help="Path to libonnxruntime_providers_cuda.so")
    ap.add_argument("--ort-lib-dir", type=Path, default=None, help="Directory containing ORT shared libraries")
    ap.add_argument("--plane-lib", type=Path, default=None, help="Path to libqwen4_plane.so")
    ap.add_argument(
        "--context-tiers",
        type=str,
        default="",
        help="Optional comma-separated fixed-capacity tier ONNX graphs to emit alongside unified model.onnx (default: none, since unified model.onnx serves 32k/128k/256k)",
    )
    ap.add_argument("--prefill-chunk", type=int, default=None, help="Override model.qwen4_graph.prefill.chunk")
    ap.add_argument("--prefill-chunk-tokens", type=int, default=None, help="Alias for --prefill-chunk")
    ap.add_argument("--stop-token-id", type=int, default=None, help="Single stop token ID override")
    ap.add_argument("--stop-token-ids", type=str, default=None, help="Comma-separated stop token IDs override")
    ap.add_argument(
        "--offload-mode", choices=OFFLOAD_MODES, default=None, help="Optional explicit session.moe.offload.mode"
    )
    ap.add_argument(
        "--offload-placement", choices=OFFLOAD_PLACEMENTS, default="adaptive", help="session.moe.offload.placement"
    )
    ap.add_argument(
        "--device-expert-bytes", type=budget_bytes, default=None, help="session.moe.offload.device_expert_bytes"
    )
    ap.add_argument(
        "--host-expert-bytes", type=budget_bytes, default=None, help="session.moe.offload.host_expert_bytes"
    )
    ap.add_argument(
        "--peer-device-ids",
        type=str,
        default=None,
        help="Optional session.moe.offload.peer_device_ids ('auto', 'disabled', or 'd1[,d2,...,d7]')",
    )
    ap.add_argument(
        "--peer-device-expert-bytes",
        type=budget_bytes,
        default=None,
        help="Optional session.moe.offload.peer_device_expert_bytes",
    )
    ap.add_argument(
        "--parallel-devices",
        type=str,
        default=None,
        help="Optional model.qwen4_graph.parallel_devices ('auto' or 'd0,d1[,...,d7]')",
    )
    ap.add_argument("--target-resident-slots", type=int, default=None, help="Per-layer resident expert slot cap")
    ap.add_argument(
        "--total-resident-slots", type=int, default=None, help="Total resident expert slots across all layers"
    )
    ap.add_argument(
        "--min-slots-per-layer",
        type=int,
        default=None,
        help="Minimum slots per layer when spreading --total-resident-slots",
    )
    ap.add_argument(
        "--uniform-profile-slots", action="store_true", help="Spread --total-resident-slots uniformly across layers"
    )
    ap.add_argument(
        "--linear-bits",
        type=int,
        choices=(4, 8),
        default=None,
        help="Quantization bit-width for non-MoE linear projections (GDN/QSA/PLE); lm_head remains 8-bit and router/shared-expert remain BF16 (default: the width of --reuse-banks-from banks, else 8). Reusing banks packed at another width rebuilds them from --hf-dir or fails",
    )
    ap.add_argument("--copy", action="store_true", help="Copy weight files instead of hard-linking")
    ap.add_argument(
        "--clean-package",
        action="store_true",
        help="Output a clean runtime-only model package (omits provider/*, *.tsv, *.lock, bank_metadata.json, qmoe_bank_metadata.json, package_manifest.json, generation_config.json; sets plane_library='' and ep.cuda.gemm_tactic_cache_to_model='0' while preserving runtime_profiles)",
    )
    ap.add_argument(
        "--clean-from",
        type=Path,
        default=None,
        help="Export a clean runtime-only model package directly from an existing built package folder into --out (implies --clean-package)",
    )
    ap.add_argument(
        "--fused-kernels",
        action="store_true",
        help="With --clean-from: rewrite the exported Qwen4-35B-A3B package for the fused CUDA kernels (recurrence, shared "
        "expert and drafter operators, a smaller drafter head). The result needs an ONNX Runtime with these operators; see "
        "README.md, section 3",
    )
    ap.add_argument(
        "--int4-dense",
        action="store_true",
        help="With --fused-kernels: also convert the dense projections that tolerate it from INT8 to INT4. Decodes faster and "
        "moves the logits away from those of the unquantized model; see README.md, section 3. Reads the weights from --hf-dir, "
        "the checkpoint the package was built from",
    )
    ap.add_argument(
        "--dense-calibration",
        type=Path,
        default=None,
        help="With --int4-dense: the statistics that calibrate_qwen4_dense.py collected with the --clean-from package. The "
        "rounding error of each weight column is then compensated in later ones, at the same size and speed",
    )
    ap.add_argument(
        "--runtime-profiles",
        type=Path,
        default=None,
        help="JSON file providing runtime_profiles (either a JSON array or an object/genai_config.json with a top-level 'runtime_profiles' array) instead of auto-generating them",
    )
    ap.add_argument(
        "--tree-budget",
        type=int,
        default=None,
        help=f"Export a package that verifies trees of this many drafts ({MIN_TREE_BUDGET}..{MAX_TREE_BUDGET}) of its "
        "DFlash2 drafter instead of chains, for one request slot; needs --indexer-dtype fp32 or a profile with it",
    )
    add_precision_cli_args(ap)
    return ap


def _default_qmoe_layer_count(hf_dir: Path | None, reuse_banks_from: Path | None, base_pkg: Path | None) -> int:
    """Return the target layer count the default all-INT4 QMoE recipe must cover, without loading any weights.

    Mirrors how the build resolves the target architecture: a `--base-pkg` graph's QMoE nodes, then `--hf-dir`, then
    the architecture recorded with `--reuse-banks-from` banks, and finally the default Qwen3.8 geometry.
    """
    if base_pkg is not None and (base_pkg / "model.onnx").is_file():
        nodes = qmoe_nodes(onnx.load(str(base_pkg / "model.onnx"), load_external_data=False))
        if nodes:
            return len(nodes)
    if hf_dir is not None:
        return gb.TargetArchSpec.from_hf_dir(hf_dir).num_hidden_layers
    for src in (reuse_banks_from, base_pkg):
        if src is not None and src.is_dir():
            rec_arch, _, _ = gb.load_bank_arch_metadata(src)
            if rec_arch is not None:
                return rec_arch.num_hidden_layers
    return gb.DEFAULT_TARGET_ARCH.num_hidden_layers


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    for flag, reason in REMOVED_OPTIONS.items():
        if getattr(args, flag.lstrip("-").replace("-", "_")) is not None:
            parser.error(f"{flag} was removed: {reason}")

    if (
        args.prefill_chunk is not None
        and args.prefill_chunk_tokens is not None
        and args.prefill_chunk != args.prefill_chunk_tokens
    ):
        parser.error(
            f"--prefill-chunk ({args.prefill_chunk}) and --prefill-chunk-tokens ({args.prefill_chunk_tokens}) disagree"
        )
    prefill_chunk = args.prefill_chunk if args.prefill_chunk is not None else args.prefill_chunk_tokens
    try:
        rope_config = (
            RopeConfig.from_dict(json.loads(args.rope_config.read_text())) if args.rope_config else RopeConfig()
        )
        capacity = None
        if args.max_context_length is not None or args.cache_layout == "fixed" or args.rope_config is not None:
            capacity = ContextCapacity(
                DEFAULT_MAX_CONTEXT_LENGTH if args.max_context_length is None else args.max_context_length,
                args.cache_layout,
            )
        pcfg = resolve_precision_config(args)
        if capacity is not None and pcfg.is_non_default():
            raise ValueError("Configurable RoPE/context exports currently support only default component precision")
        if args.base_pkg is not None and capacity is not None:
            raise ValueError("Use --reuse-banks-from for configurable RoPE/context export, not --base-pkg")
        if capacity is not None and args.context_tiers:
            raise ValueError("Explicit capacity exports contain one target graph; omit --context-tiers")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    if args.tree_budget is not None:
        if not MIN_TREE_BUDGET <= args.tree_budget <= MAX_TREE_BUDGET:
            parser.error(f"--tree-budget must lie in [{MIN_TREE_BUDGET}, {MAX_TREE_BUDGET}]")
        if args.base_pkg is not None or args.clean_from is not None:
            parser.error(
                "--tree-budget exports a new target graph; --base-pkg and --clean-from keep the one of the package. "
                "Convert an exported package with tools/python/qwen4_ubtree/build_ubtree_package.py"
            )

    stop_ids: list[int] | None = None
    if args.stop_token_ids is not None:
        stop_ids = [int(x.strip()) for x in args.stop_token_ids.split(",") if x.strip()]
    elif args.stop_token_id is not None:
        stop_ids = [args.stop_token_id]

    if (args.clean_package or args.clean_from is not None) and any(
        p is not None for p in (args.provider_lib, args.ort_lib_dir, args.plane_lib)
    ):
        parser.error(
            "--clean-package / --clean-from excludes bundled provider binaries; omit --provider-lib, --ort-lib-dir, and --plane-lib"
        )

    if args.fused_kernels and args.clean_from is None:
        parser.error("--fused-kernels rewrites an existing package; pass it with --clean-from")
    if args.int4_dense and not args.fused_kernels:
        parser.error("--int4-dense is an addition to --fused-kernels")
    if args.int4_dense and args.hf_dir is None:
        parser.error("--int4-dense needs --hf-dir, the checkpoint the package was built from")
    if args.dense_calibration is not None and not args.int4_dense:
        parser.error("--dense-calibration is an addition to --int4-dense")

    if args.clean_from is not None:
        if args.out is None:
            parser.error("--out is required with --clean-from")
        if (
            any(
                v is not None
                for v in (
                    args.base_pkg,
                    args.reuse_banks_from,
                    args.preset,
                    args.presets,
                    args.qmoe_xyz,
                    args.x_int4,
                    args.y_int3,
                    args.z_int2,
                    args.rope_config,
                    args.max_context_length,
                )
            )
            or args.cache_layout != "unified"
            or args.context_tiers
            or pcfg.is_non_default()
        ):
            parser.error(
                "--clean-from exports an existing built package as-is; omit --base-pkg, --reuse-banks-from, --preset/--presets, QMoE partitioning, RoPE/capacity, and precision-conversion flags"
            )
        try:
            export_clean_package(
                args.clean_from,
                args.out,
                copy=args.copy,
                link_root=args.link_root,
                tactic_cache_dir=args.tactic_cache_dir,
                prefill_chunk=prefill_chunk,
                stop_token_ids=stop_ids,
                offload_mode=args.offload_mode,
                offload_placement=args.offload_placement,
                device_expert_bytes=args.device_expert_bytes,
                host_expert_bytes=args.host_expert_bytes,
                external_data_layout=pcfg.external_data_layout,
                consolidate_data_files=pcfg.consolidate_data_files,
                ple_num_files=pcfg.ple_num_files,
                runtime_profiles_json=args.runtime_profiles,
                fused_kernels=args.fused_kernels,
                int4_dense_hf_dir=args.hf_dir if args.int4_dense else None,
                dense_calibration=args.dense_calibration,
                dflash_dir=args.dflash_dir,
            )
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        return 0

    build_hf_dir, build_dflash_dir = args.hf_dir, args.dflash_dir
    if args.base_pkg is None and args.reuse_banks_from is None:
        build_hf_dir = build_hf_dir or DEFAULT_HF_DIR
        build_dflash_dir = build_dflash_dir or DEFAULT_DFLASH_DIR
        if not build_hf_dir.exists() or not build_dflash_dir.exists():
            parser.error(
                "Provide --hf-dir and --dflash-dir (or --base-pkg / --from-package) to build the ONNX model package"
            )

    tiers = tuple(t.strip() for t in args.context_tiers.split(",") if t.strip())

    build_jobs: list[tuple[Path, dict]] = []
    preset_list_raw = args.presets or args.preset
    if preset_list_raw is not None:
        names = [s.strip() for s in preset_list_raw.split(",") if s.strip()]
        expanded: list[str] = []
        for nm in names:
            if nm in ("rc5_all", "rc5", "all_rc5"):
                expanded.extend(RC5_CORE_PRESETS)
            elif nm in ("rc6_all", "rc6", "all_rc6"):
                expanded.extend(RC6_CORE_PRESETS)
            elif nm in ("rc8_all", "rc8", "all_rc8"):
                expanded.extend(RC8_CORE_PRESETS)
            elif nm == "all":
                expanded.extend(PRESETS.keys())
            else:
                expanded.append(nm)
        # A preset named twice (directly, through an alias, or inside a group) is built once.
        expanded = list(dict.fromkeys(PRESET_ALIASES.get(nm, nm) for nm in expanded))
        destinations: dict[Path, str] = {}
        for nm in expanded:
            spec = resolve_preset_spec(nm)
            pkg_name = spec["pkg_name"] + args.name_suffix
            if args.out is not None and len(expanded) == 1:
                out_dir = args.out
            elif args.models_root is not None:
                out_dir = args.models_root / pkg_name
            else:
                parser.error("--out or --models-root is required when building presets")
            if (previous := destinations.setdefault(out_dir.resolve(), nm)) != nm:
                parser.error(f"Presets {previous!r} and {nm!r} both write {out_dir}")
            build_jobs.append((out_dir, spec))
    else:
        if args.qmoe_xyz is not None:
            x, y, z = args.qmoe_xyz
        elif args.x_int4 is not None or args.y_int3 is not None or args.z_int2 is not None:
            if args.x_int4 is None or args.y_int3 is None or args.z_int2 is None:
                parser.error(
                    "Specify all three of --x-int4 (-x), --y-int3 (-y), and --z-int2 (-z), or use --qmoe-xyz / --preset"
                )
            x, y, z = args.x_int4, args.y_int3, args.z_int2
        else:
            default_layers = _default_qmoe_layer_count(args.hf_dir, args.reuse_banks_from, args.base_pkg)
            x, y, z = default_layers, 0, 0

        spec = {
            "x": x,
            "y": y,
            "z": z,
            "bs4": args.bs4,
            "bs3": args.bs3,
            "bs2": args.bs2,
            "kl_mode": args.kl_mode,
        }
        if args.out is not None:
            out_dir = args.out
        elif args.models_root is not None:
            avg_b = (4 * x + 3 * y + 2 * z) / float(max(1, x + y + z))
            b_tag = f"{avg_b:.3f}".rstrip("0").rstrip(".").replace(".", "b")
            pkg_name = (
                f"qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_{b_tag}_x{x:02d}_y{y:02d}_z{z:02d}_b{args.bs3}"
                f"{args.name_suffix}"
            )
            out_dir = args.models_root / pkg_name
        else:
            parser.error("--out or --models-root is required")
        build_jobs.append((out_dir, spec))

    for out_dir, _ in build_jobs:
        reject_output_overlap(out_dir, {"--rope-config": args.rope_config})

    try:
        base_pcfg = resolve_precision_config(args)
        job_pcfgs = []
        for _out_dir, spec in build_jobs:
            pcfg = base_pcfg
            if "precision_profile" in spec and args.precision_profile == "default":
                spec_args = argparse.Namespace(**vars(args))
                spec_args.precision_profile = spec["precision_profile"]
                if spec.get("consolidate_data_files") and args.consolidate_data_files is None:
                    spec_args.consolidate_data_files = True
                if spec.get("emit_1m_yarn_variant") and args.emit_1m_yarn_variant is None:
                    spec_args.emit_1m_yarn_variant = True
                pcfg = resolve_precision_config(spec_args)
            if capacity is not None and pcfg.is_non_default():
                raise ValueError("Configurable RoPE/context exports currently support only default component precision")
            job_pcfgs.append(pcfg)
    except ValueError as e:
        parser.error(str(e))

    if args.tree_budget is not None and any(pcfg.indexer_dtype != "fp32" for pcfg in job_pcfgs):
        parser.error(
            "--tree-budget needs float32 QSA index caches: use an fp32 precision profile such as "
            "--precision-profile fp32_int8kv_v2, or --indexer-dtype fp32"
        )
    if args.tree_budget is not None and any(pcfg.emit_1m_yarn_variant for pcfg in job_pcfgs):
        parser.error(
            "--tree-budget packages have one set of QSA constants for all targets, and model_1m.onnx rotates with YaRN "
            "tables of its own: add --no-emit-1m-yarn-variant"
        )

    any_clean_job = args.clean_package or any(bool(spec.get("clean_package")) for _, spec in build_jobs)
    if any_clean_job and any(p is not None for p in (args.provider_lib, args.ort_lib_dir, args.plane_lib)):
        parser.error(
            "Clean package presets exclude bundled provider binaries; omit --provider-lib, --ort-lib-dir, and --plane-lib"
        )

    # A precision override reads checkpoint weights after the base build. When the package's weights come from
    # --base-pkg, or from offline --reuse-banks-from banks, the checkpoint read must be the one they were built from.
    precision_hf_dir = build_hf_dir or DEFAULT_HF_DIR
    weights_source = args.base_pkg or (args.reuse_banks_from if args.hf_dir is None else None)
    if weights_source is not None and any(
        pcfg.is_non_default() and precision_config_needs_hf_checkpoint(pcfg) for pcfg in job_pcfgs
    ):
        try:
            precision_fp = _requested_checkpoint_fingerprint(precision_hf_dir, "--hf-dir")
        except ValueError as exc:
            parser.error(f"{exc}. Precision overrides read weights from the checkpoint the package was built from")
        recorded_fp = _recorded_checkpoint_fingerprint(weights_source.resolve(), "checkpoint_fingerprint")
        if recorded_fp is None or recorded_fp != precision_fp:
            reason = "records no checkpoint fingerprint" if recorded_fp is None else "was built from another checkpoint"
            parser.error(
                f"Precision overrides read weights from {precision_hf_dir}, but {weights_source} {reason}; pass "
                "--hf-dir with the checkpoint the package was built from"
            )

    multi_job_reuse = len(build_jobs) > 1 and args.reuse_banks_from is None
    # Every requested step runs on staged packages, which replace previous packages only after all of them succeed.
    with ExitStack() as output_cleanup:
        staged_outputs: dict[Path, Path] = {}
        first_built_out: Path | None = None
        for (out_dir, spec), pcfg in zip(build_jobs, job_pcfgs, strict=True):
            eff_reuse = args.reuse_banks_from or (staged_outputs[first_built_out] if first_built_out else None)
            eff_pool_dir = args.pool_dir
            if (
                eff_pool_dir is None
                and first_built_out is not None
                and args.base_pkg is None
                and not args.reuse_banks_from
            ):
                # Keep the shared pool beside the published packages, not inside the first one's staging directory.
                eff_pool_dir = first_built_out.resolve().parent / "_qmoe_lowbit_shared_banks"
            eff_kl_mode = spec.get("kl_mode", args.kl_mode)
            if eff_kl_mode == "auto" and pcfg.gdn_precision == "fp32":
                eff_kl_mode = "auto_fp32"
            eff_clean = bool(args.clean_package or spec.get("clean_package"))
            defer_clean = eff_clean and (pcfg.is_non_default() or pcfg.wants_consolidation() or multi_job_reuse)
            _build_rc5_package(
                out_dir,
                args.base_pkg,
                _output_cleanup=output_cleanup,
                _staged_outputs=staged_outputs,
                _reuse_source=first_built_out if args.reuse_banks_from is None else None,
                x_int4=spec["x"],
                y_int3=spec["y"],
                z_int2=spec["z"],
                bs4=spec.get("bs4", args.bs4),
                bs3=spec.get("bs3", args.bs3),
                bs2=spec.get("bs2", args.bs2),
                kl_mode=eff_kl_mode,
                study_json=args.kl_study_json,
                pool_dir=eff_pool_dir,
                hf_dir=build_hf_dir,
                dflash_dir=build_dflash_dir,
                reuse_banks_from=eff_reuse,
                kv_scale_file=args.kv_scale_file,
                expert_profile=args.expert_profile,
                provider_lib=args.provider_lib,
                ort_lib_dir=args.ort_lib_dir,
                plane_lib=args.plane_lib,
                context_tiers=tiers,
                prefill_chunk=prefill_chunk,
                stop_token_ids=stop_ids,
                offload_mode=args.offload_mode,
                offload_placement=args.offload_placement,
                device_expert_bytes=args.device_expert_bytes,
                host_expert_bytes=args.host_expert_bytes,
                peer_device_ids=args.peer_device_ids,
                peer_device_expert_bytes=args.peer_device_expert_bytes,
                parallel_devices=args.parallel_devices,
                target_resident_slots=args.target_resident_slots,
                total_resident_slots=args.total_resident_slots,
                min_slots_per_layer=args.min_slots_per_layer,
                uniform_profile_slots=args.uniform_profile_slots,
                link_root=args.link_root,
                copy=args.copy,
                rope_config=rope_config,
                capacity=capacity,
                tactic_cache_dir=args.tactic_cache_dir,
                linear_bits=args.linear_bits,
                clean_package=eff_clean,
                _defer_clean_finalize=defer_clean,
                ple_num_files=pcfg.effective_ple_num_files(),
                runtime_profiles_json=args.runtime_profiles,
                tree_budget=args.tree_budget,
            )
            staged = staged_outputs[out_dir]
            if pcfg.is_non_default():
                apply_precision_config_to_package(
                    staged,
                    pcfg,
                    hf_dir=precision_hf_dir,
                    clean_package=eff_clean,
                    tactic_cache_dir=args.tactic_cache_dir,
                    runtime_profiles_json=args.runtime_profiles,
                    _defer_clean_finalize=multi_job_reuse,
                )
            elif pcfg.wants_consolidation():
                keep_bank_meta = not eff_clean or multi_job_reuse
                apply_external_data_layout(
                    staged,
                    external_data_layout=pcfg.external_data_layout,
                    consolidate_data_files=bool(pcfg.consolidate_data_files),
                    ple_num_files=pcfg.ple_num_files,
                    include_bank_metadata=keep_bank_meta,
                )
                if eff_clean and not multi_job_reuse:
                    finalize_clean_package_dir(staged, tactic_cache_dir=args.tactic_cache_dir)
            if args.tree_budget is not None:
                finish_tree_package(staged, args.tree_budget)
            if first_built_out is None:
                first_built_out = out_dir

        if multi_job_reuse:
            for out_dir, spec in build_jobs:
                if args.clean_package or spec.get("clean_package"):
                    finalize_clean_package_dir(staged_outputs[out_dir], tactic_cache_dir=args.tactic_cache_dir)
        for out_dir, _spec in build_jobs:
            _publish_package_output(staged_outputs[out_dir], out_dir)
            _link_package_root(out_dir, args.link_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

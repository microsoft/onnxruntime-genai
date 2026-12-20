"""Op-level tests for the Qwen4 speculative-tree ORT ops (CUDA).

For random trees, the output of tree row r must equal the last row of a linear run over r's root path:

- CausalConvWithState (extended path, dilation 1 and 3): output rows and present state of chain trees;
- PackedSparseAttentionIndexer (qsa): selected cache rows (linear position P + i <-> tree row P + path[i]) in the dense
  and the sparse (hierarchical top-k) regime, for every committed tail length P % 4; capture rows hold raw keys.

  PYTHONPATH=<ORT python package with the CUDA plugin> python test_tree_ops.py
"""

from __future__ import annotations

import argparse

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

F32 = TensorProto.FLOAT
I32 = TensorProto.INT32
I64 = TensorProto.INT64
MS = "com.microsoft"


def session(graph: onnx.GraphProto) -> ort.InferenceSession:
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid(MS, 1)])
    model.ir_version = 10
    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CUDAExecutionProvider"])


def random_tree(rng: np.random.Generator, rows: int) -> np.ndarray:
    parents = np.full(rows, -1, dtype=np.int32)
    for r in range(1, rows):
        parents[r] = rng.integers(0, r)
    return parents


def path_of(parents: np.ndarray, row: int) -> list[int]:
    path = []
    while row >= 0:
        path.append(row)
        row = int(parents[row])
    return path[::-1]


# ---------------------------------------------------------------------------------------------------------------------
def conv_session(channels: int, kernel: int, dilation: int, state_length: int, capacity: int):
    node = helper.make_node(
        "CausalConvWithState", ["x", "w", "", "past", "tree"], ["y", "present", "update"], domain=MS,
        activation="silu", channels_last=1, dilation=dilation, input_channels=channels, input_channel_offset=0,
        ndim=1, state_channels_last=0, state_length=state_length, state_update_capacity=capacity)
    graph = helper.make_graph(
        [node], "conv",
        [helper.make_tensor_value_info("x", F32, ["B", "L", channels]),
         helper.make_tensor_value_info("w", F32, [channels, 1, kernel]),
         helper.make_tensor_value_info("past", F32, ["B", channels, state_length]),
         helper.make_tensor_value_info("tree", I32, ["T"])],
        [helper.make_tensor_value_info("y", F32, None), helper.make_tensor_value_info("present", F32, None),
         helper.make_tensor_value_info("update", F32, None)])
    return session(graph)


def test_conv(rng: np.random.Generator, dilation: int, kernel: int = 4, channels: int = 256, rows: int = 8) -> None:
    state_length = (kernel - 1) * dilation
    capacity = rows - 1
    sess = conv_session(channels, kernel, dilation, state_length, capacity)
    w = rng.standard_normal((channels, 1, kernel)).astype(np.float32) * 0.5
    past = rng.standard_normal((1, channels, state_length)).astype(np.float32)
    x = rng.standard_normal((1, rows, channels)).astype(np.float32)
    for trial in range(8):
        parents = random_tree(rng, rows) if trial else np.arange(-1, rows - 1, dtype=np.int32)
        y, present, update = sess.run(None, {"x": x, "w": w, "past": past, "tree": parents})
        for r in range(rows):
            path = path_of(parents, r)
            xl = x[:, path, :]
            yl, pl, _ = sess.run(None, {"x": xl, "w": w, "past": past, "tree": np.full(len(path), -2, np.int32)})
            np.testing.assert_allclose(y[0, r], yl[0, -1], rtol=1e-5, atol=1e-5, err_msg=f"conv d{dilation} row {r}")
            if trial == 0 and r == rows - 1:
                np.testing.assert_allclose(present, pl, rtol=0, atol=0, err_msg="chain present state")
        np.testing.assert_array_equal(update[0, :capacity], x[0, :capacity], err_msg="capture rows")
    print(f"CausalConvWithState tree dilation {dilation}: ok")


# ---------------------------------------------------------------------------------------------------------------------
def indexer_session(state_capacity: int, token_budget: int, capacity: int, tree: bool, max_position: int):
    heads, size, ratio = 4, 128, 4
    names = ["query", "key", "qnorm", "knorm", "cos", "sin", "cu", "past", "", "", "",
             "position_ids" if tree else "", "past_key_state", "past_kv_buffer", "", "past_state_lengths",
             "capture_count", "", "", "", "", ""]
    if tree:
        names.append("tree")
    node = helper.make_node(
        "PackedSparseAttentionIndexer", names,
        ["selected", "counts", "present_key_state", "present_kv_buffer", "", "present_lengths", "update"],
        domain=MS, policy_mode="qsa", compress_ratio=ratio, state_capacity=state_capacity,
        state_update_capacity=capacity, token_budget=token_budget, epsilon=1e-6, scale=1.0 / np.sqrt(size))
    inputs = [
        helper.make_tensor_value_info("query", F32, ["T", heads * size]),
        helper.make_tensor_value_info("key", F32, ["T", size]),
        helper.make_tensor_value_info("qnorm", F32, [size]),
        helper.make_tensor_value_info("knorm", F32, [size]),
        helper.make_tensor_value_info("cos", F32, [max_position, 32]),
        helper.make_tensor_value_info("sin", F32, [max_position, 32]),
        helper.make_tensor_value_info("cu", I32, [2]),
        helper.make_tensor_value_info("past", I32, [1]),
        helper.make_tensor_value_info("past_key_state", F32, [1, state_capacity, size]),
        helper.make_tensor_value_info("past_kv_buffer", F32, [1, 2 * ratio - 1, size]),
        helper.make_tensor_value_info("past_state_lengths", I32, [1, 2]),
        helper.make_tensor_value_info("capture_count", I32, [1]),
    ]
    if tree:
        inputs += [helper.make_tensor_value_info("position_ids", I64, ["T"]),
                   helper.make_tensor_value_info("tree", I32, ["T"])]
    outputs = [helper.make_tensor_value_info(n, t, None) for n, t in
               [("selected", I32), ("counts", I32), ("present_key_state", F32), ("present_kv_buffer", F32),
                ("present_lengths", I32), ("update", F32)]]
    return session(helper.make_graph([node], "indexer", inputs, outputs))


def test_indexer(rng: np.random.Generator, past_length: int, token_budget: int, rows: int = 8,
                 state_capacity: int = 8259) -> None:
    heads, size, ratio = 4, 128, 4
    capacity = rows - 1
    max_position = past_length + 64
    tree_sess = indexer_session(state_capacity, token_budget, capacity, True, max_position)
    linear_sess = indexer_session(state_capacity, token_budget, capacity, False, max_position)
    angles = np.arange(max_position)[:, None] * (1e-2 / (1.0 + np.arange(32)[None, :]))
    cos, sin = np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)
    blocks, tail = divmod(past_length, ratio)
    key_state = np.zeros((1, state_capacity, size), np.float32)
    key_state[0, :blocks] = rng.standard_normal((blocks, size)).astype(np.float32)
    kv_buffer = np.zeros((1, 2 * ratio - 1, size), np.float32)
    kv_buffer[0, :tail] = rng.standard_normal((tail, size)).astype(np.float32)
    common = {
        "qnorm": (1.0 + 0.1 * rng.standard_normal(size)).astype(np.float32),
        "knorm": (1.0 + 0.1 * rng.standard_normal(size)).astype(np.float32),
        "cos": cos, "sin": sin, "past": np.array([past_length], np.int32), "past_key_state": key_state,
        "past_kv_buffer": kv_buffer, "past_state_lengths": np.array([[blocks, tail]], np.int32),
    }
    query = rng.standard_normal((rows, heads * size)).astype(np.float32)
    key = rng.standard_normal((rows, size)).astype(np.float32)
    # Make the path blocks competitive in the sparse regime: bias the new keys toward the queries.
    key += 0.5 * query[:, :size]
    for trial in range(6):
        parents = random_tree(rng, rows) if trial else np.arange(-1, rows - 1, dtype=np.int32)
        depth = np.array([len(path_of(parents, r)) - 1 for r in range(rows)])
        out = tree_sess.run(None, {**common, "query": query, "key": key, "cu": np.array([0, rows], np.int32),
                                   "capture_count": np.array([capacity], np.int32),
                                   "position_ids": (past_length + depth).astype(np.int64), "tree": parents})
        selected, counts, update = out[0], out[1], out[5]
        for r in range(rows):
            path = path_of(parents, r)
            ref = linear_sess.run(None, {**common, "query": query[path], "key": key[path],
                                         "cu": np.array([0, len(path)], np.int32),
                                         "capture_count": np.array([min(capacity, len(path))], np.int32)})
            ref_sel = ref[0][-1][: ref[1][-1]]
            mapped = {int(v) if v < past_length else past_length + path[v - past_length] for v in ref_sel}
            got = set(int(v) for v in selected[r][: counts[r]])
            assert got == mapped, (f"P={past_length} budget={token_budget} trial {trial} row {r}: "
                                   f"{len(got ^ mapped)} differ ({sorted(got - mapped)[:8]} / {sorted(mapped - got)[:8]})")
            assert np.all(selected[r][counts[r]:] == -1), "padding"
        np.testing.assert_array_equal(update[0, :capacity], key[:capacity], err_msg="capture rows hold raw keys")
    print(f"PackedSparseAttentionIndexer tree P={past_length} token_budget={token_budget}: ok")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    test_conv(rng, 1)
    test_conv(rng, 3)
    for past_length in (996, 997, 998, 999):  # dense: 250 blocks < 512
        test_indexer(rng, past_length, 2048)
    for past_length in (6000, 6001, 6002, 6003):  # sparse, hierarchical top-k (1500 blocks)
        test_indexer(rng, past_length, 2048)
    for past_length in (200, 203):  # sparse with a small budget (50 blocks, top 8)
        test_indexer(rng, past_length, 32, state_capacity=128)
    print("all tree op tests passed")


if __name__ == "__main__":
    main()

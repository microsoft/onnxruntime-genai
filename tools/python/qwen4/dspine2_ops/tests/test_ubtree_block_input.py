# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
import pytest
import torch
from dspine2_ops.testing import OpRunner

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

HIDDEN = 2048


def randn(*shape):
    return torch.randn(*shape, device="cuda").bfloat16()


@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize("rows", [[1], [5], [3, 1, 8], [40, 2]])
def test_last_rows(rows, cuda_graph):
    context = randn(sum(rows), HIDDEN)
    cumulative = torch.tensor([0, *rows], device="cuda").cumsum(0)
    inputs = {
        "context": context,
        "cumulative": (cumulative + 8 * torch.arange(len(rows) + 1, device="cuda")).int(),
        "input_ids": torch.zeros(8 * len(rows), dtype=torch.int64, device="cuda"),
    }
    got = OpRunner(
        "UBTreeLastRows", inputs, {"last": ((len(rows), HIDDEN), torch.bfloat16)}, cuda_graph=cuda_graph
    ).run()["last"]
    assert torch.equal(got, context[cumulative[1:] - 1])


@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize("blocks", [1, 3])
def test_block_input(blocks, cuda_graph):
    inputs = {
        "embeddings": randn(8 * blocks, HIDDEN),
        "projected": randn(blocks, 8 * HIDDEN),
        "row_embedding": randn(8, HIDDEN),
    }
    got = OpRunner(
        "UBTreeBlockInput", inputs, {"sum": ((8 * blocks, HIDDEN), torch.bfloat16)}, cuda_graph=cuda_graph
    ).run()["sum"]
    want = (
        inputs["embeddings"].float()
        + inputs["projected"].view(-1, HIDDEN).float()
        + inputs["row_embedding"].float().repeat(blocks, 1)
    )
    assert torch.equal(got, want.bfloat16())

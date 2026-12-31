# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Calibrated INT4 rounding of dense projections: the statistics of calibrate_qwen4_dense.py and the rounding that uses them.

Plain rounding takes the nearest step for every weight, as if the inputs of a projection were unrelated. They are not, so other
columns can compensate the error that a rounded column leaves in the output. With the second moments H = E[x x^T] of the inputs
x, the columns are rounded one after the other, and the error of each is subtracted from the columns that follow, in the
proportions that cancel most of it (GPTQ, https://arxiv.org/abs/2210.17323).
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Self

import numpy as np
import torch

_FORMAT = 1
_INFO = "info"


def weight_digest(blocks: np.ndarray, scales: np.ndarray) -> str:
    """Identifies an INT8 weight by its contents: statistics are only used for the weights they were collected with."""
    digest = hashlib.blake2b(np.ascontiguousarray(blocks), digest_size=16)
    digest.update(np.ascontiguousarray(scales))
    return digest.hexdigest()


def save_moments(path: Path, moments: dict[str, np.ndarray], digests: dict[str, str], tokens: int) -> None:
    """Writes E[x x^T], a float32 matrix [K, K], for every weight."""
    info = json.dumps({"format": _FORMAT, "tokens": tokens, "weights": digests})
    with open(path, "wb") as file:
        np.savez(file, **{_INFO: np.array(info)}, **moments)


class InputMoments:
    """The statistics file of calibrate_qwen4_dense.py. Matrices are read when they are used."""

    def __init__(self, path: Path):
        self.path = Path(path)
        try:
            self._file = np.load(self.path, allow_pickle=False)
            info = json.loads(str(self._file[_INFO]))
        except (ValueError, KeyError, IndexError, zipfile.BadZipFile):
            info = {}
        if info.get("format") != _FORMAT:
            raise ValueError(f"{self.path} is not a statistics file of calibrate_qwen4_dense.py")
        self._digests = info["weights"]

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def matrix(self, name: str, blocks: np.ndarray, scales: np.ndarray) -> np.ndarray:
        """The matrix of the weight `name`, whose INT8 contents are `blocks` and `scales`."""
        if self._digests.get(name) != weight_digest(blocks, scales):
            raise ValueError(f"{self.path} has no statistics for these contents of {name}")
        return self._file[name]


def best_scales(
    blocks: torch.Tensor, qmin: float, qmax: float, importance: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """The BF16 scale with the smallest squared error of each block [..., block_size], and the codes it gives.

    `importance` weights the errors of the columns.
    """
    amax = blocks.abs().amax(dim=-1)
    # With a negative scale the largest value can take the code qmin, which has no positive counterpart.
    largest = blocks.gather(-1, blocks.abs().argmax(dim=-1, keepdim=True)).squeeze(-1)
    signed_amax = torch.where(largest > 0, -amax, amax).double()
    best = None
    for factor in (None, *np.linspace(0.70, 1.12, 22)):
        scales = (amax / qmax if factor is None else (signed_amax * factor / qmax).float()).to(torch.bfloat16)
        step = scales.float().unsqueeze(-1)
        codes = torch.where(step != 0, torch.round(blocks / step), torch.zeros_like(blocks)).clamp(qmin, qmax)
        errors = (codes * step - blocks).square()
        error = (errors if importance is None else errors * importance).sum(dim=-1)
        if best is None:
            best = error, scales, codes
        else:
            better = error < best[0]
            best = (
                torch.where(better, error, best[0]),
                torch.where(better, scales, best[1]),
                torch.where(better.unsqueeze(-1), codes, best[2]),
            )
    return best[1], best[2]


def feedback_factor(moments: torch.Tensor, damping: float = 0.01, *, name: str | None = None) -> torch.Tensor | None:
    """The upper Cholesky factor U of H^-1, or None when `moments` is all zeros (fall back to plain rounding).

    Row j holds the proportions in which later columns compensate an error of column j.
    `damping` times the mean of the diagonal is added to it: some inputs are almost linear combinations of others.
    """
    label = f" for {name}" if name else ""
    if moments.ndim != 2 or moments.shape[0] != moments.shape[1] or moments.shape[0] == 0:
        raise ValueError(
            f"invalid calibration matrix{label}: expected non-empty square 2D tensor, got {tuple(moments.shape)}"
        )
    matrix = moments.double().clone()
    if not torch.isfinite(matrix).all():
        raise ValueError(f"invalid calibration matrix{label}: contains non-finite values")
    if torch.count_nonzero(matrix).item() == 0:
        return None
    diag = matrix.diagonal()
    if (diag < 0).any() or diag.mean().item() <= 0:
        raise ValueError(f"invalid calibration matrix{label}: diagonal must be non-negative with positive mean")
    if not torch.allclose(matrix, matrix.T, rtol=1e-4, atol=1e-5 * float(matrix.abs().max())):
        raise ValueError(f"invalid calibration matrix{label}: matrix is not symmetric")
    matrix.diagonal().add_(damping * diag.mean())
    try:
        inverse = torch.cholesky_inverse(torch.linalg.cholesky(matrix))
        return torch.linalg.cholesky(inverse, upper=True).float()
    except torch.linalg.LinAlgError as exc:
        raise ValueError(f"invalid calibration matrix{label}: Cholesky factorization failed ({exc})") from exc


@torch.no_grad()
def round_with_feedback(
    weight: torch.Tensor, factor: torch.Tensor, qmin: float, qmax: float, block_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Codes [rows, K] and BF16 scales [rows, K / block_size] of a weight, with the feedback_factor of its inputs."""
    left = weight.float().clone()  # what the columns that are not rounded yet have to represent
    codes, scales = torch.empty_like(left), []
    for start in range(0, left.shape[1], block_size):
        block, later = slice(start, start + block_size), slice(start + block_size, None)
        values, inner = left[:, block], factor[block, block]
        scale, _ = best_scales(values, qmin, qmax, inner.diagonal() ** -2)
        step = scale.float()
        errors = torch.empty_like(values)
        for j in range(block_size):
            code = torch.where(step != 0, torch.round(values[:, j] / step), torch.zeros_like(step)).clamp(qmin, qmax)
            codes[:, start + j] = code
            errors[:, j] = (values[:, j] - code * step) / inner[j, j]
            values[:, j:] -= errors[:, j, None] * inner[j, j:]
        left[:, later] -= errors @ factor[block, later]
        scales.append(scale)
    return codes, torch.stack(scales, dim=1)

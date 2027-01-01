# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import json
import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = ROOT / "benchmark" / "python" / "benchmark_e2e.py"


@pytest.mark.parametrize(
    "options, warmup, repetitions",
    [([], 5, 10), (["-w", "2", "-r", "7"], 2, 7), (["--warmup", "0", "--repetitions", "1"], 0, 1)],
)
def test_benchmark_run_counts(monkeypatch, tmp_path, test_data_path, options, warmup, repetitions):
    for dependency in ("pandas", "psutil", "tqdm"):
        pytest.importorskip(dependency, reason=f"The optional E2E benchmark requires {dependency}")

    model_root = Path(test_data_path) if test_data_path else ROOT / "test" / "models"
    model = model_root / "hf-internal-testing" / "tiny-random-gpt2-fp32"
    output = tmp_path / "results.json"
    argv = [str(BENCHMARK), "-i", str(model), "-e", "cpu", "-l", "8", "-g", "4", "-o", str(output)]
    argv.extend(["--use_random_tokens", "--chat_template", "{input}", *options])
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.syspath_prepend(str(BENCHMARK.parent))
    runpy.run_path(str(BENCHMARK), run_name="__main__")

    (record,) = json.loads(output.read_text())
    assert record["config"]["warmup_runs"] == warmup
    assert record["config"]["measured_runs"] == repetitions
    assert ("first_warmup_append_tokens_latency_ms" in record["metrics"]) == bool(warmup)

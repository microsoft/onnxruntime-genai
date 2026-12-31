# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = ROOT / "benchmark" / "python" / "benchmark_e2e.py"

for dependency in ("pandas", "psutil", "tqdm"):
    pytest.importorskip(dependency, reason=f"The optional E2E benchmark requires {dependency}")


def test_wall_clock_aggregation_when_repetitions_do_different_work(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCHMARK.parent))
    benchmark = importlib.import_module("benchmark_e2e")
    times = [2.0, 1.0, 1.0]
    token_counts = [4, 1, 16]
    assert benchmark.wall_clock_throughput(times, token_counts, "mean") == 21 / 4
    assert benchmark.wall_clock_throughput(times, token_counts, "median") == 2


@pytest.mark.parametrize(
    "batch_size,generated,max_length,aggregation,extra_args,processed_per_sequence",
    [
        (1, 2, -1, "mean", [], 6),  # Model default is not a token count.
        (2, 3, 20, "median", ["--reuse_generator"], 7),  # Unused capacity must not count.
        (2, 5, 6, "mean", [], 6),  # The cap allows two, not five, generated tokens.
    ],
)
def test_wall_clock_counts_processed_tokens(
    tmp_path, test_data_path, batch_size, generated, max_length, aggregation, extra_args, processed_per_sequence
):
    model_root = Path(test_data_path) if test_data_path else ROOT / "test" / "models"
    model = model_root / "hf-internal-testing" / "tiny-random-gpt2-fp32"
    output = tmp_path / "results.json"
    subprocess.run(
        [
            sys.executable,
            str(BENCHMARK),
            "-i",
            str(model),
            "-o",
            str(output),
            "--execution_provider=cpu",
            "--chat_template={input}",
            "--use_random_tokens",
            "--prompt_lengths=4",
            f"--batch_sizes={batch_size}",
            f"--generation_lengths={generated}",
            f"--max_lengths={max_length}",
            f"--aggregation={aggregation}",
            "--top_k=1",
            "--warmup=1",
            "--repetitions=3",
            *extra_args,
        ],
        check=True,
    )
    (record,) = json.loads(output.read_text(encoding="utf-8"))
    assert record["config"]["max_length"] == max_length
    metrics = record["metrics"]
    assert metrics["wall_clock_throughput_tps"] * metrics["wall_clock_time_s"] == pytest.approx(
        batch_size * processed_per_sequence
    )

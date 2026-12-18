# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import json
import subprocess
import sys
from pathlib import Path

import pytest


def test_random_prompt_length_is_per_sequence(tmp_path):
    root = Path(__file__).resolve().parents[2]
    model = root / "test" / "models" / "hf-internal-testing" / "tiny-random-gpt2-fp32"
    output = tmp_path / "results.json"
    subprocess.run(
        [
            sys.executable,
            str(root / "benchmark" / "python" / "benchmark_e2e.py"),
            f"--input_folder={model}",
            "--execution_provider=cpu",
            "--chat_template={input}",
            "--use_random_tokens",
            "--batch_sizes=1,2",
            "--prompt_lengths=4",
            "--generation_lengths=3",
            "--top_k=1",
            "--warmup=0",
            "--repetitions=1",
            f"--output={output}",
        ],
        check=True,
    )

    records = json.loads(output.read_text())
    assert [row["config"]["batch_size"] for row in records] == [1, 2]
    for row in records:
        config, metrics = row["config"], row["metrics"]
        assert config["prompt_length"] == 4
        # Multiplying the rate by the measured duration recovers the token count, independent of machine speed.
        tokens = metrics["tokenization_throughput_tps"] * metrics["tokenization_latency_ms"] / 1000
        assert tokens == pytest.approx(config["batch_size"] * 4)

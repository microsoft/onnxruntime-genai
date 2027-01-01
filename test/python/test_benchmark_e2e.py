# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def benchmark(monkeypatch):
    path = Path(__file__).resolve().parents[2] / "benchmark" / "python" / "benchmark_e2e.py"
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("benchmark_e2e_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "options, expected",
    [
        ([], False),
        (["-pm"], True),
        (["--print_memory_usage", "-v"], True),
        (["--print_memory_usage", "False"], False),
        (["-pm", "0"], False),
        (["-pm", "True"], True),
        (["--print_memory_usage=1"], True),
    ],
)
def test_print_memory_usage(benchmark, options, expected):
    args = benchmark.parse_args(["-i", "model", *options])
    assert args.print_memory_usage is expected


def test_invalid_print_memory_usage(benchmark, capsys):
    with pytest.raises(SystemExit) as error:
        benchmark.parse_args(["-i", "model", "-pm", "maybe"])
    assert error.value.code == 2
    assert "--print_memory_usage" in capsys.readouterr().err

# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def parser():
    path = Path(__file__).resolve().parents[2] / "benchmark" / "python" / "toolcalling" / "toolcall_parsing.py"
    spec = importlib.util.spec_from_file_location("toolcall_parsing", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("as_array", [False, True])
def test_score_nested_tagged_call(parser, as_array):
    arguments = {"items": ["a]b", "c"], "config": {"label": "}"}}
    call = {"name": "lookup", "arguments": arguments}
    case = {
        "name": "lookup_case",
        "tools": [{"name": "lookup", "parameters": {"properties": {"items": {}, "config": {}}}}],
        "expected_function": "lookup",
        "expected_arguments": arguments,
    }
    text = "First: <|tool_call|> " + json.dumps([call] if as_array else call) + " trailing text"
    score = parser.score_case(case, text)
    assert score["call_format"] == "tagged_json"
    assert score["correct"]
    assert score["arguments"] == arguments


def test_skip_malformed_tagged_call(parser):
    assert parser.parse_tool_calls('<|tool_call|>{"name":') == ([], None)
    calls, call_format = parser.parse_tool_calls('<|tool_call|>{bad} <|tool_call|>{"name":"lookup"}')
    assert call_format == "tagged_json"
    assert calls == [{"name": "lookup", "arguments": {}}]

# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Check CUDA plugin placement and numerical parity for one diffusion component."""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def create_session(args):
    options = ort.SessionOptions()
    options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    if args.profile_prefix:
        options.enable_profiling = True
        options.profile_file_prefix = str(args.profile_prefix)

    cpu_provider = "CPUExecutionProvider"
    if args.cuda_plugin is None:
        return ort.InferenceSession(args.model, sess_options=options, providers=[cpu_provider]), cpu_provider

    provider = "CUDAExecutionProvider"
    ort.register_execution_provider_library(provider, str(args.cuda_plugin.resolve(strict=True)))
    device_id = str(args.device_id)
    devices = [
        ep
        for ep in ort.get_ep_devices()
        if ep.ep_name == provider
        and (ep.ep_options.get("device_id") or ep.ep_metadata.get("cuda_device_id")) == device_id
    ]
    if len(devices) != 1:
        raise RuntimeError(f"Expected one CUDA plugin device with ID {args.device_id}; found {len(devices)}.")
    options.add_provider_for_devices(devices, {})
    if not args.allow_cpu_node:
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    session = ort.InferenceSession(args.model, sess_options=options)
    session.disable_fallback()
    if provider not in session.get_providers():
        raise RuntimeError("Session did not attach the registered CUDA plugin.")
    return session, provider


def check_placement(session, expected_provider, allowed_cpu_nodes):
    placements = {}
    for subgraph in session.get_provider_graph_assignment_info():
        placements.setdefault(subgraph.ep_name, []).extend(
            f"{node.domain}:{node.op_type}/{node.name}" for node in subgraph.get_nodes()
        )
    if not placements.get(expected_provider):
        raise RuntimeError(f"No nodes were assigned to {expected_provider}: {placements}")

    actual_cpu_nodes = set()
    for provider, nodes in placements.items():
        if provider == expected_provider:
            continue
        if provider != "CPUExecutionProvider":
            raise RuntimeError(f"Unexpected provider {provider}: {nodes}")
        actual_cpu_nodes.update(nodes)
    if actual_cpu_nodes != allowed_cpu_nodes:
        raise RuntimeError(
            f"Unexpected CPU assignments: {sorted(actual_cpu_nodes - allowed_cpu_nodes)}; "
            f"stale allowlist entries: {sorted(allowed_cpu_nodes - actual_cpu_nodes)}"
        )
    return {provider: sorted(nodes) for provider, nodes in sorted(placements.items())}


def qualify(args):
    start = time.perf_counter()
    session, provider = create_session(args)
    load_ms = (time.perf_counter() - start) * 1000
    try:
        placements = check_placement(session, provider, set(args.allow_cpu_node))
        with (
            np.load(args.inputs, allow_pickle=False) as inputs,
            np.load(args.reference, allow_pickle=False) as reference,
        ):
            expected_inputs = {value.name: value.type for value in session.get_inputs()}
            if set(expected_inputs) != set(inputs.files):
                raise ValueError(f"Expected input arrays {sorted(expected_inputs)}, got {sorted(inputs.files)}.")
            outputs = [value.name for value in session.get_outputs()]
            if missing := set(outputs) - set(reference.files):
                raise ValueError(f"Missing reference arrays for graph outputs: {sorted(missing)}.")
            feeds = dict(inputs.items())
            for name, value in feeds.items():
                if expected_inputs[name] == "tensor(float16)" and value.dtype == np.float32:
                    feeds[name] = value.astype(np.float16)
                elif name == "timestep" and expected_inputs[name] == "tensor(int64)" and value.dtype == np.float32:
                    if value.ndim != 0 or not float(value).is_integer() or not -(2**63) <= float(value) < 2**63:
                        raise ValueError("An INT64 timestep requires an integral scalar in range.")
                    feeds[name] = value.astype(np.int64)
            actual = session.run(outputs, feeds)
            for name, result in zip(outputs, actual, strict=True):
                np.testing.assert_array_equal(np.isfinite(result), True, err_msg=name)
                np.testing.assert_allclose(
                    result, reference[name], rtol=args.rtol, atol=args.atol, equal_nan=False, err_msg=name
                )
            samples = []
            for _ in range(args.runs):
                start = time.perf_counter()
                session.run(outputs, feeds)
                samples.append((time.perf_counter() - start) * 1000)
    finally:
        profile = session.end_profiling() if args.profile_prefix else None
    return {
        "ort_build": ort.get_build_info(),
        "plugin": str(args.cuda_plugin.resolve()) if args.cuda_plugin else None,
        "assignments": placements,
        "session_create_ms": load_ms,
        "warm_run_median_ms_including_transfers": statistics.median(samples),
        "warm_run_max_ms_including_transfers": max(samples),
        "profile": profile,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--inputs", type=Path, required=True, help="NPZ archive keyed by ONNX input names.")
    parser.add_argument("--reference", type=Path, required=True, help="NPZ archive keyed by ONNX output names.")
    providers = parser.add_mutually_exclusive_group(required=True)
    providers.add_argument("--cuda-plugin", type=Path, help="Standalone CUDA EP library to register.")
    providers.add_argument("--cpu-reference", action="store_true", help="Run the component on CPU instead.")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument(
        "--allow-cpu-node",
        action="append",
        default=[],
        metavar="DOMAIN:OP/NAME",
        help="Expected CPU-only node in the optimized CUDA graph. May be specified multiple times.",
    )
    parser.add_argument("--profile-prefix", type=Path)
    parser.add_argument("--rtol", type=float, required=True)
    parser.add_argument("--atol", type=float, required=True)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if args.runs < 1 or args.device_id < 0:
        parser.error("--runs must be positive and --device-id must be nonnegative.")
    if not all(np.isfinite(tol) and tol >= 0 for tol in (args.rtol, args.atol)):
        parser.error("Tolerances must be finite and nonnegative.")
    if args.cpu_reference and args.allow_cpu_node:
        parser.error("--allow-cpu-node is only valid with --cuda-plugin.")
    print(json.dumps(qualify(args), indent=2))


if __name__ == "__main__":
    main()
